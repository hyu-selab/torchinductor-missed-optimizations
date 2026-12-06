# AOT ID: ['1_forward']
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


# kernel path: /workspace/work/survey/cache/ws/cwsayezw3gvqyw5ziu6gjwgefzfn5txuiduajzzvw6vamybxhp62.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_poi_fused_0 = async_compile.triton('triton_poi_fused_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 3456, 'x': 1728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 48
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 3)
    y1 = yindex // 3
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 27*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p4/cp42rlkbn3f2zib6ys4fblu2hmjzo5b2vhk4gd2lqfq67zrri7yo.py
# Unsorted Source Nodes: [], Original ATen: []
# Source node to ATen node mapping:
triton_poi_fused_1 = async_compile.triton('triton_poi_fused_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8, 'x': 65536}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_1', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1806336, 'x': 1204224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 6
    xnumel = 50176
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 3)
    y1 = yindex // 3
    tmp0 = tl.load(in_ptr0 + (x2 + 50176*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 150528*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/g4/cg4e4mr2cv4d22fyavpxmz6fhmupv3nyn6hgy2vwlvdw5poqjlg7.py
# Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_2 => var_mean
# Graph fragment:
#   %convolution : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=convolution]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf3,%buf4,%buf5
triton_red_fused__native_batch_norm_legit_functional_2 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 1680896, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_2(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 16)
    x1 = xindex // 16
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_2 + 2048*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wb/cwbuky3taxjl5tp5uoi2zitg7mxytk3t6r5iuktetohbxwayrhbi.py
# Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_2 => var_mean
# Graph fragment:
#   %buf3 : Tensor "f32[1, 16, 1, 1, 196][3136, 1, 3136, 3136, 16]cuda:0" = PlaceHolder[target=buf3]
#   %buf4 : Tensor "f32[1, 16, 1, 1, 196][3136, 1, 3136, 3136, 16]cuda:0" = PlaceHolder[target=buf4]
#   %buf5 : Tensor "f32[1, 16, 1, 1, 196][3136, 1, 3136, 3136, 16]cuda:0" = PlaceHolder[target=buf5]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf6,%buf7,%buf8
triton_red_fused__native_batch_norm_legit_functional_3 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 32, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_3', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 38400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_3(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 32
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 16)
    x1 = xindex // 16
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_2 + 1568*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 16*r0_2 + 1568*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr2 + (x0 + 16*r0_2 + 1568*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_combine(
            tmp6_mean, tmp6_m2, tmp6_weight,
            tmp3, tmp4, tmp5
        )
        tmp6_mean = tl.where(r0_mask & xmask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    tl.store(out_ptr0 + (x3), tmp6, xmask)
    tl.store(out_ptr1 + (x3), tmp10, xmask)
    tl.store(out_ptr2 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/en/cenm27ec43yrgztfpbclz45e6mkffswjphqcrzsrbmivkjuye6ht.py
# Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_2 => add_1, add_2, add_3, mul_1, mul_2, mul_3, mul_4, mul_5, rsqrt, squeeze, squeeze_2, var_mean
# Graph fragment:
#   %buf6 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf6]
#   %buf7 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf7]
#   %buf8 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf8]
#   %buf10 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf10]
#   %getitem_1 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=getitem_1]
#   %copy__1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=copy__1]
#   %add_2 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=add_2]
#   %copy__2 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=copy__2]
#   %add_3 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=add_3]
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 0.001), kwargs = {})
#   %rsqrt : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_1,), kwargs = {})
#   %squeeze : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_1, [0, 2, 3]), kwargs = {})
#   %mul_1 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze, 0.01), kwargs = {})
#   %mul_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_4, 0.99), kwargs = {})
#   %add_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %mul_2), kwargs = {})
#   %squeeze_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem, [0, 2, 3]), kwargs = {})
#   %mul_3 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_2, 1.0000398612827361), kwargs = {})
#   %mul_4 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_3, 0.01), kwargs = {})
#   %mul_5 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_5, 0.99), kwargs = {})
#   %add_3 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %mul_5), kwargs = {})
#   %copy__1 : Tensor "f32[16][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_4, %add_2), kwargs = {})
#   %copy__2 : Tensor "f32[16][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_5, %add_3), kwargs = {})
#   return %getitem_1,%buf10,%rsqrt,%add_2,%buf488,%add_3,%buf491
triton_per_fused__native_batch_norm_legit_functional_copy__4 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__4', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1024, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 16
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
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
    tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 25088.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0000398612827361, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7d/c7dth34ww3jwr6iftdtt7rjqtsj2wb5hasst2w72vqilu77uuzuw.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_2 => add_4, mul, mul_6, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3
#   input_3 => add_5, clamp_max, clamp_min, div, mul_7
# Graph fragment:
#   %convolution : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=convolution]
#   %getitem_1 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=getitem_1]
#   %rsqrt : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=rsqrt]
#   %primals_6 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_6]
#   %primals_7 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_7]
#   %add_4 : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=add_4]
#   %sub : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %unsqueeze : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_6, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %mul_6 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_1), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_7, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %add_4 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %unsqueeze_3), kwargs = {})
#   %add_5 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_4, 3), kwargs = {})
#   %clamp_min : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_5, 0), kwargs = {})
#   %clamp_max : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 6), kwargs = {})
#   %mul_7 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, %clamp_max), kwargs = {})
#   %div : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_7, 6), kwargs = {})
#   return %add_4,%div
triton_poi_fused__native_batch_norm_legit_functional_hardswish_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jx/cjxggr5k55mpuk52mxjvccjbkmdi2bsnlytm4oe2mpuemtouyy35.py
# Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_5 => add_7, add_8, add_9, mul_10, mul_11, mul_12, mul_13, mul_9, rsqrt_1, squeeze_3, squeeze_5, var_mean_1
# Graph fragment:
#   %buf19 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf19]
#   %buf20 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf20]
#   %buf21 : Tensor "f32[1, 16, 1, 1, 2][32, 1, 32, 32, 16]cuda:0" = PlaceHolder[target=buf21]
#   %buf23 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf23]
#   %getitem_3 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=getitem_3]
#   %copy__4 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=copy__4]
#   %add_8 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=add_8]
#   %copy__5 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=copy__5]
#   %add_9 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=add_9]
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_1, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_7 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 0.001), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %squeeze_3 : Tensor "f32[16][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_3, [0, 2, 3]), kwargs = {})
#   %mul_9 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_3, 0.01), kwargs = {})
#   %mul_10 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_10, 0.99), kwargs = {})
#   %add_8 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %squeeze_5 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_2, [0, 2, 3]), kwargs = {})
#   %mul_11 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_5, 1.0000398612827361), kwargs = {})
#   %mul_12 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, 0.01), kwargs = {})
#   %mul_13 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_11, 0.99), kwargs = {})
#   %add_9 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %mul_13), kwargs = {})
#   %copy__4 : Tensor "f32[16][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_10, %add_8), kwargs = {})
#   %copy__5 : Tensor "f32[16][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_11, %add_9), kwargs = {})
#   return %getitem_3,%buf23,%rsqrt_1,%add_8,%buf496,%add_9,%buf499
triton_per_fused__native_batch_norm_legit_functional_copy__6 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__6', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1152, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 16
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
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
    tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 25088.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0000398612827361, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bn/cbncee6yu7iktycpxjp3b5zt4rcw6ttvtn724fq4anl3p4wksapy.py
# Topologically Sorted Source Nodes: [input_5, input_6], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_5 => add_10, add_7, mul_14, mul_8, rsqrt_1, sub_1, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7, var_mean_1
#   input_6 => relu
# Graph fragment:
#   %convolution_1 : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=convolution_1]
#   %getitem_3 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf23 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf23]
#   %primals_12 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_12]
#   %primals_13 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_13]
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_1, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_7 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 0.001), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %sub_1 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %getitem_3), kwargs = {})
#   %mul_8 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_12, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_14 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_13, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_10 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_10,), kwargs = {})
#   return %relu
triton_poi_fused__native_batch_norm_legit_functional_relu_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_7', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 25088.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/av/cavelflyu2lmzobr37cj2j7lnxjsk2fdcl7urjjz4hjogo6oixex.py
# Topologically Sorted Source Nodes: [input_8, result], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
# Source node to ATen node mapping:
#   input_8 => add_12, add_15, mul_15, mul_21, rsqrt_2, sub_2, unsqueeze_10, unsqueeze_11, unsqueeze_8, unsqueeze_9, var_mean_2
#   result => add_16
# Graph fragment:
#   %convolution_2 : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=convolution_2]
#   %getitem_5 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf35 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf35]
#   %primals_18 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_18]
#   %primals_19 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=primals_19]
#   %div : Tensor "f32[2, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=div]
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_2, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_12 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 0.001), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %sub_2 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %getitem_5), kwargs = {})
#   %mul_15 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %unsqueeze_8 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_18, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %mul_21 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_15, %unsqueeze_9), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_19, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %add_15 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %unsqueeze_11), kwargs = {})
#   %add_16 : Tensor "f32[2, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %div), kwargs = {})
#   return %add_16
triton_poi_fused__native_batch_norm_legit_functional_add_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_add_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_add_8', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6422784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_add_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), None)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 25088.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/db/cdbeg4pflgffmnqjftm3sdh5excwmzitqm564kid6t6eexsi27lu.py
# Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_10 => var_mean_3
# Graph fragment:
#   %convolution_3 : Tensor "f32[2, 64, 112, 112][802816, 1, 7168, 64]cuda:0" = PlaceHolder[target=convolution_3]
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf40,%buf41,%buf42
triton_red_fused__native_batch_norm_legit_functional_9 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_9', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 6723584, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_9(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 12544
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 64)
    x1 = xindex // 64
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_2 + 8192*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gj/cgje2r6z26wvast7xj4ot2v7z5mv6uyh4uueziw2wbpkk7njez4l.py
# Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_10 => var_mean_3
# Graph fragment:
#   %buf40 : Tensor "f32[1, 64, 1, 1, 196][12544, 1, 12544, 12544, 64]cuda:0" = PlaceHolder[target=buf40]
#   %buf41 : Tensor "f32[1, 64, 1, 1, 196][12544, 1, 12544, 12544, 64]cuda:0" = PlaceHolder[target=buf41]
#   %buf42 : Tensor "f32[1, 64, 1, 1, 196][12544, 1, 12544, 12544, 64]cuda:0" = PlaceHolder[target=buf42]
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf43,%buf44,%buf45
triton_red_fused__native_batch_norm_legit_functional_10 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_10', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 153600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_10(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 64)
    x1 = xindex // 64
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_2 + 6272*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (x0 + 64*r0_2 + 6272*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr2 + (x0 + 64*r0_2 + 6272*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_combine(
            tmp6_mean, tmp6_m2, tmp6_weight,
            tmp3, tmp4, tmp5
        )
        tmp6_mean = tl.where(r0_mask & xmask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    tl.store(out_ptr0 + (x3), tmp6, xmask)
    tl.store(out_ptr1 + (x3), tmp10, xmask)
    tl.store(out_ptr2 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fv/cfviuwo6ci4oho6nq2dkjm2ubui2kcv7q57q23phwhrusazhipfd.py
# Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_10 => add_18, add_19, add_20, mul_23, mul_24, mul_25, mul_26, mul_27, rsqrt_3, squeeze_11, squeeze_9, var_mean_3
# Graph fragment:
#   %buf43 : Tensor "f32[1, 64, 1, 1, 2][128, 1, 128, 128, 64]cuda:0" = PlaceHolder[target=buf43]
#   %buf44 : Tensor "f32[1, 64, 1, 1, 2][128, 1, 128, 128, 64]cuda:0" = PlaceHolder[target=buf44]
#   %buf45 : Tensor "f32[1, 64, 1, 1, 2][128, 1, 128, 128, 64]cuda:0" = PlaceHolder[target=buf45]
#   %buf47 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=buf47]
#   %getitem_7 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %copy__10 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=copy__10]
#   %add_19 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=add_19]
#   %copy__11 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=copy__11]
#   %add_20 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=add_20]
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_18 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 0.001), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %squeeze_9 : Tensor "f32[64][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_7, [0, 2, 3]), kwargs = {})
#   %mul_23 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_9, 0.01), kwargs = {})
#   %mul_24 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_22, 0.99), kwargs = {})
#   %add_19 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %mul_24), kwargs = {})
#   %squeeze_11 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_6, [0, 2, 3]), kwargs = {})
#   %mul_25 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_11, 1.0000398612827361), kwargs = {})
#   %mul_26 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, 0.01), kwargs = {})
#   %mul_27 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_23, 0.99), kwargs = {})
#   %add_20 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %mul_27), kwargs = {})
#   %copy__10 : Tensor "f32[64][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_22, %add_19), kwargs = {})
#   %copy__11 : Tensor "f32[64][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_23, %add_20), kwargs = {})
#   return %getitem_7,%buf47,%rsqrt_3,%add_19,%buf512,%add_20,%buf515
triton_per_fused__native_batch_norm_legit_functional_copy__11 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__11', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 4608, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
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
    tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 25088.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0000398612827361, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ed/cedumdhsfkx3o2v6bwpoyijvrubymxunaqwdweg5xvou5ssubpeu.py
# Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_10 => add_18, add_21, mul_22, mul_28, rsqrt_3, sub_3, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, var_mean_3
#   input_11 => relu_1
# Graph fragment:
#   %convolution_3 : Tensor "f32[2, 64, 112, 112][802816, 1, 7168, 64]cuda:0" = PlaceHolder[target=convolution_3]
#   %getitem_7 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf47 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=buf47]
#   %primals_24 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_24]
#   %primals_25 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_25]
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_3, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_18 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 0.001), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %sub_3 : Tensor "f32[2, 64, 112, 112][802816, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %getitem_7), kwargs = {})
#   %mul_22 : Tensor "f32[2, 64, 112, 112][802816, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_24, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_28 : Tensor "f32[2, 64, 112, 112][802816, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_25, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_21 : Tensor "f32[2, 64, 112, 112][802816, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_28, %unsqueeze_15), kwargs = {})
#   %relu_1 : Tensor "f32[2, 64, 112, 112][802816, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_21,), kwargs = {})
#   return %relu_1
triton_poi_fused__native_batch_norm_legit_functional_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_12', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 19268608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1605632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 25088.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sy/csyqnigj5xi3hvi33mabwgcbu3zidxh42heuvcc2hbnc2jt3e27u.py
# Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_13 => var_mean_4
# Graph fragment:
#   %convolution_4 : Tensor "f32[2, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=convolution_4]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_4, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf52,%buf53,%buf54
triton_red_fused__native_batch_norm_legit_functional_13 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_13', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 1680896, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_13(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 64)
    x1 = xindex // 64
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_2 + 8192*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7f/c7fknh3c7olei2rvmm7tignirqj6lxbgoua7dnxxk3cxpf6f7mg2.py
# Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_13 => add_23, add_24, add_25, mul_30, mul_31, mul_32, mul_33, mul_34, rsqrt_4, squeeze_12, squeeze_14, var_mean_4
# Graph fragment:
#   %buf52 : Tensor "f32[1, 64, 1, 1, 49][3136, 1, 3136, 3136, 64]cuda:0" = PlaceHolder[target=buf52]
#   %buf53 : Tensor "f32[1, 64, 1, 1, 49][3136, 1, 3136, 3136, 64]cuda:0" = PlaceHolder[target=buf53]
#   %buf54 : Tensor "f32[1, 64, 1, 1, 49][3136, 1, 3136, 3136, 64]cuda:0" = PlaceHolder[target=buf54]
#   %buf56 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=buf56]
#   %getitem_9 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=getitem_9]
#   %copy__13 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=copy__13]
#   %add_24 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=add_24]
#   %copy__14 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=copy__14]
#   %add_25 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=add_25]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_4, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_23 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 0.001), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %squeeze_12 : Tensor "f32[64][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_9, [0, 2, 3]), kwargs = {})
#   %mul_30 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_12, 0.01), kwargs = {})
#   %mul_31 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_28, 0.99), kwargs = {})
#   %add_24 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_30, %mul_31), kwargs = {})
#   %squeeze_14 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_8, [0, 2, 3]), kwargs = {})
#   %mul_32 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_14, 1.0001594642002871), kwargs = {})
#   %mul_33 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, 0.01), kwargs = {})
#   %mul_34 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_29, 0.99), kwargs = {})
#   %add_25 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %mul_34), kwargs = {})
#   %copy__13 : Tensor "f32[64][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_28, %add_24), kwargs = {})
#   %copy__14 : Tensor "f32[64][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_29, %add_25), kwargs = {})
#   return %getitem_9,%buf56,%rsqrt_4,%add_24,%buf520,%add_25,%buf523
triton_per_fused__native_batch_norm_legit_functional_copy__14 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__14', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 40704, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__14(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 64*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 6272.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0001594642002871, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i5/ci5jjm2awepif74oasohy4ky6kuw35tqok6an3lnmq72ybmbarro.py
# Topologically Sorted Source Nodes: [input_13, input_14], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_13 => add_23, add_26, mul_29, mul_35, rsqrt_4, sub_4, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, var_mean_4
#   input_14 => relu_2
# Graph fragment:
#   %convolution_4 : Tensor "f32[2, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=convolution_4]
#   %getitem_9 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf56 : Tensor "f32[1, 64, 1, 1][64, 1, 64, 64]cuda:0" = PlaceHolder[target=buf56]
#   %primals_30 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_30]
#   %primals_31 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=primals_31]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_4, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_23 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 0.001), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %sub_4 : Tensor "f32[2, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %getitem_9), kwargs = {})
#   %mul_29 : Tensor "f32[2, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %unsqueeze_16 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_30, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %mul_35 : Tensor "f32[2, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_29, %unsqueeze_17), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_31, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %add_26 : Tensor "f32[2, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_19), kwargs = {})
#   %relu_2 : Tensor "f32[2, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_26,), kwargs = {})
#   return %relu_2
triton_poi_fused__native_batch_norm_legit_functional_relu_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_15', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 6272.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/76/c763k43qqc7rd6sct43dcnrptlbnvxqlh5lmv6ix3yn3dfkcbz6a.py
# Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_16 => var_mean_5
# Graph fragment:
#   %convolution_5 : Tensor "f32[2, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=convolution_5]
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_5, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf61,%buf62,%buf63
triton_red_fused__native_batch_norm_legit_functional_16 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_16', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 630336, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_16(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1176
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 24)
    x1 = xindex // 24
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 24*r0_2 + 3072*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wd/cwdsy5qqh7m2dgsvv76sln33uslxnri45wctla244rvq443shsjt.py
# Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_16 => add_28, add_29, add_30, mul_37, mul_38, mul_39, mul_40, mul_41, rsqrt_5, squeeze_15, squeeze_17, var_mean_5
# Graph fragment:
#   %buf61 : Tensor "f32[1, 24, 1, 1, 49][1176, 1, 1176, 1176, 24]cuda:0" = PlaceHolder[target=buf61]
#   %buf62 : Tensor "f32[1, 24, 1, 1, 49][1176, 1, 1176, 1176, 24]cuda:0" = PlaceHolder[target=buf62]
#   %buf63 : Tensor "f32[1, 24, 1, 1, 49][1176, 1, 1176, 1176, 24]cuda:0" = PlaceHolder[target=buf63]
#   %buf65 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=buf65]
#   %getitem_11 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=getitem_11]
#   %copy__16 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=copy__16]
#   %add_29 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=add_29]
#   %copy__17 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=copy__17]
#   %add_30 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=add_30]
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_5, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_28 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 0.001), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %squeeze_15 : Tensor "f32[24][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_11, [0, 2, 3]), kwargs = {})
#   %mul_37 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_15, 0.01), kwargs = {})
#   %mul_38 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_34, 0.99), kwargs = {})
#   %add_29 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %mul_38), kwargs = {})
#   %squeeze_17 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_10, [0, 2, 3]), kwargs = {})
#   %mul_39 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_17, 1.0001594642002871), kwargs = {})
#   %mul_40 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_39, 0.01), kwargs = {})
#   %mul_41 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_35, 0.99), kwargs = {})
#   %add_30 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_40, %mul_41), kwargs = {})
#   %copy__16 : Tensor "f32[24][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_34, %add_29), kwargs = {})
#   %copy__17 : Tensor "f32[24][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_35, %add_30), kwargs = {})
#   return %getitem_11,%buf65,%rsqrt_5,%add_29,%buf528,%add_30,%buf531
triton_per_fused__native_batch_norm_legit_functional_copy__17 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__17', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 15264, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 24
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 24*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 24*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 24*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 6272.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0001594642002871, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/po/cpoihqi7umuoatveqohjs3tf2tqhqhgax3jslt7yl2iu6cucw35e.py
# Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_16 => add_28, add_31, mul_36, mul_42, rsqrt_5, sub_5, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23, var_mean_5
# Graph fragment:
#   %convolution_5 : Tensor "f32[2, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=convolution_5]
#   %getitem_11 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=getitem_11]
#   %buf65 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=buf65]
#   %primals_36 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=primals_36]
#   %primals_37 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=primals_37]
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_5, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_28 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 0.001), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %sub_5 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %getitem_11), kwargs = {})
#   %mul_36 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_36, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_42 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_37, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_31 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_42, %unsqueeze_23), kwargs = {})
#   return %add_31
triton_poi_fused__native_batch_norm_legit_functional_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_18', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1806720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 24)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 6272.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nw/cnwkhninb7npz5zsbl7dyvn6nacbftppxyzepksqwbr6t3hk2qvf.py
# Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_18 => var_mean_6
# Graph fragment:
#   %convolution_6 : Tensor "f32[2, 72, 56, 56][225792, 1, 4032, 72]cuda:0" = PlaceHolder[target=convolution_6]
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_6, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf70,%buf71,%buf72
triton_red_fused__native_batch_norm_legit_functional_19 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_19', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 1891008, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_19(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3528
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 72)
    x1 = xindex // 72
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 72*r0_2 + 9216*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6o/c6ou7skoylilj3axokbg7pit2ebdm45mmijau7j42czhcm6ia2xv.py
# Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_18 => add_33, add_34, add_35, mul_44, mul_45, mul_46, mul_47, mul_48, rsqrt_6, squeeze_18, squeeze_20, var_mean_6
# Graph fragment:
#   %buf70 : Tensor "f32[1, 72, 1, 1, 49][3528, 1, 3528, 3528, 72]cuda:0" = PlaceHolder[target=buf70]
#   %buf71 : Tensor "f32[1, 72, 1, 1, 49][3528, 1, 3528, 3528, 72]cuda:0" = PlaceHolder[target=buf71]
#   %buf72 : Tensor "f32[1, 72, 1, 1, 49][3528, 1, 3528, 3528, 72]cuda:0" = PlaceHolder[target=buf72]
#   %buf74 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=buf74]
#   %getitem_13 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=getitem_13]
#   %copy__19 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=copy__19]
#   %add_34 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=add_34]
#   %copy__20 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=copy__20]
#   %add_35 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=add_35]
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_6, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_33 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 0.001), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %squeeze_18 : Tensor "f32[72][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_13, [0, 2, 3]), kwargs = {})
#   %mul_44 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_18, 0.01), kwargs = {})
#   %mul_45 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_40, 0.99), kwargs = {})
#   %add_34 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_44, %mul_45), kwargs = {})
#   %squeeze_20 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_12, [0, 2, 3]), kwargs = {})
#   %mul_46 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_20, 1.0001594642002871), kwargs = {})
#   %mul_47 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, 0.01), kwargs = {})
#   %mul_48 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_41, 0.99), kwargs = {})
#   %add_35 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %mul_48), kwargs = {})
#   %copy__19 : Tensor "f32[72][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_40, %add_34), kwargs = {})
#   %copy__20 : Tensor "f32[72][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_41, %add_35), kwargs = {})
#   return %getitem_13,%buf74,%rsqrt_6,%add_34,%buf536,%add_35,%buf539
triton_per_fused__native_batch_norm_legit_functional_copy__20 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__20', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 45792, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 72
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    tmp0 = tl.load(in_ptr0 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 6272.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0001594642002871, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/id/cidwh5n3lcnavdlecscigy7rlk4bljbncrbalzb47e4vivsg3ihj.py
# Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_18 => add_33, add_36, mul_43, mul_49, rsqrt_6, sub_6, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, var_mean_6
#   input_19 => relu_3
# Graph fragment:
#   %convolution_6 : Tensor "f32[2, 72, 56, 56][225792, 1, 4032, 72]cuda:0" = PlaceHolder[target=convolution_6]
#   %getitem_13 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf74 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=buf74]
#   %primals_42 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=primals_42]
#   %primals_43 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=primals_43]
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_6, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_33 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 0.001), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %sub_6 : Tensor "f32[2, 72, 56, 56][225792, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %getitem_13), kwargs = {})
#   %mul_43 : Tensor "f32[2, 72, 56, 56][225792, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
#   %unsqueeze_24 : Tensor "f32[72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_42, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[72, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %mul_49 : Tensor "f32[2, 72, 56, 56][225792, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_43, %unsqueeze_25), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_43, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[72, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %add_36 : Tensor "f32[2, 72, 56, 56][225792, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %unsqueeze_27), kwargs = {})
#   %relu_3 : Tensor "f32[2, 72, 56, 56][225792, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_36,), kwargs = {})
#   return %relu_3
triton_poi_fused__native_batch_norm_legit_functional_relu_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_21', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5420160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 451584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 72)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 6272.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2s/c2s2iswm6u4puh7cjie3k223n2bq3edyb4kyvzdhg4oeukig2rzq.py
# Topologically Sorted Source Nodes: [input_24, result_1], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
# Source node to ATen node mapping:
#   input_24 => add_43, add_46, mul_57, mul_63, rsqrt_8, sub_8, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, var_mean_8
#   result_1 => add_47
# Graph fragment:
#   %convolution_8 : Tensor "f32[2, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=convolution_8]
#   %getitem_17 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=getitem_17]
#   %buf92 : Tensor "f32[1, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=buf92]
#   %primals_54 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=primals_54]
#   %primals_55 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=primals_55]
#   %add_31 : Tensor "f32[2, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=add_31]
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_8, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_43 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 0.001), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_43,), kwargs = {})
#   %sub_8 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %getitem_17), kwargs = {})
#   %mul_57 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_54, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %mul_63 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_57, %unsqueeze_33), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_55, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %add_46 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %unsqueeze_35), kwargs = {})
#   %add_47 : Tensor "f32[2, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_46, %add_31), kwargs = {})
#   return %add_47
triton_poi_fused__native_batch_norm_legit_functional_add_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_add_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_add_22', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2408832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_add_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 24)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 6272.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cq/ccq7zuxdyzpm2q3vjfxuytz6s4zao7j2vitoql7nqg2oid5yi4g4.py
# Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_29 => var_mean_10
# Graph fragment:
#   %convolution_10 : Tensor "f32[2, 72, 28, 28][56448, 1, 2016, 72]cuda:0" = PlaceHolder[target=convolution_10]
#   %var_mean_10 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_10, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf106,%buf107,%buf108
triton_red_fused__native_batch_norm_legit_functional_23 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_23', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 474048, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_23(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 936
    r0_numel = 121
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 72
    x0 = (xindex % 72)
    tmp13_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 121*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 1568, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 72*(((r0_2 + 121*x1) % 1568))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.full([1, 1], 1.0, tl.float32)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp11 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp13_mean_next, tmp13_m2_next, tmp13_weight_next = triton_helpers.welford_combine(
            tmp13_mean, tmp13_m2, tmp13_weight,
            tmp10, tmp11, tmp12
        )
        tmp13_mean = tl.where(r0_mask & xmask, tmp13_mean_next, tmp13_mean)
        tmp13_m2 = tl.where(r0_mask & xmask, tmp13_m2_next, tmp13_m2)
        tmp13_weight = tl.where(r0_mask & xmask, tmp13_weight_next, tmp13_weight)
    tmp14, tmp15, tmp16 = triton_helpers.welford(tmp13_mean, tmp13_m2, tmp13_weight, 1)
    tmp13 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    tmp18 = tmp16[:, None]
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp17, xmask)
    tl.store(out_ptr2 + (x3), tmp18, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o6/co6ne7qdajz3u3ylogwhfttlrahew3effek2do2zyifq5iy5d4pc.py
# Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_29 => add_54, add_55, add_56, mul_72, mul_73, mul_74, mul_75, mul_76, rsqrt_10, squeeze_30, squeeze_32, var_mean_10
# Graph fragment:
#   %buf106 : Tensor "f32[1, 72, 1, 1, 13][936, 1, 936, 936, 72]cuda:0" = PlaceHolder[target=buf106]
#   %buf107 : Tensor "f32[1, 72, 1, 1, 13][936, 1, 936, 936, 72]cuda:0" = PlaceHolder[target=buf107]
#   %buf108 : Tensor "f32[1, 72, 1, 1, 13][936, 1, 936, 936, 72]cuda:0" = PlaceHolder[target=buf108]
#   %buf110 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=buf110]
#   %getitem_21 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=getitem_21]
#   %copy__31 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=copy__31]
#   %add_55 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=add_55]
#   %copy__32 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=copy__32]
#   %add_56 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=add_56]
#   %var_mean_10 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_10, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_54 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 0.001), kwargs = {})
#   %rsqrt_10 : Tensor "f32[1, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %squeeze_30 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_21, [0, 2, 3]), kwargs = {})
#   %mul_72 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_30, 0.01), kwargs = {})
#   %mul_73 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_64, 0.99), kwargs = {})
#   %add_55 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_72, %mul_73), kwargs = {})
#   %squeeze_32 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_20, [0, 2, 3]), kwargs = {})
#   %mul_74 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_32, 1.0006381620931717), kwargs = {})
#   %mul_75 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, 0.01), kwargs = {})
#   %mul_76 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_65, 0.99), kwargs = {})
#   %add_56 : Tensor "f32[72][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %mul_76), kwargs = {})
#   %copy__31 : Tensor "f32[72][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_64, %add_55), kwargs = {})
#   %copy__32 : Tensor "f32[72][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_65, %add_56), kwargs = {})
#   return %getitem_21,%buf110,%rsqrt_10,%add_55,%buf568,%add_56,%buf571
triton_per_fused__native_batch_norm_legit_functional_copy__24 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__24', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 14112, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 72
    r0_numel = 13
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
    tmp0 = tl.load(in_ptr0 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 72*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 1568.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/za/cza2yjm4elnc7qpm6tvpfvjnnbfujcixs6jlh3gdmta3xxvugxt3.py
# Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_29 => add_57, mul_71, mul_77, sub_10, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43
#   input_30 => relu_6
# Graph fragment:
#   %convolution_10 : Tensor "f32[2, 72, 28, 28][56448, 1, 2016, 72]cuda:0" = PlaceHolder[target=convolution_10]
#   %getitem_21 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=getitem_21]
#   %rsqrt_10 : Tensor "f32[1, 72, 1, 1][72, 1, 72, 72]cuda:0" = PlaceHolder[target=rsqrt_10]
#   %primals_66 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=primals_66]
#   %primals_67 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=primals_67]
#   %sub_10 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %getitem_21), kwargs = {})
#   %mul_71 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %rsqrt_10), kwargs = {})
#   %unsqueeze_40 : Tensor "f32[72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_66, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[72, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %mul_77 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_71, %unsqueeze_41), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[72, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_67, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[72, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %add_57 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_77, %unsqueeze_43), kwargs = {})
#   %relu_6 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_57,), kwargs = {})
#   return %relu_6
triton_poi_fused__native_batch_norm_legit_functional_relu_25 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_25', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1355904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 112896
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 72)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s2/cs25uqzaqmuzkdpk3qpj4bs4vj5ytmedch46mro4j4xwsriv562q.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %relu_6 : Tensor "f32[2, 72, 28, 28][56448, 1, 2016, 72]cuda:0" = PlaceHolder[target=relu_6]
#   %mean : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf114
triton_red_fused_mean_26 = async_compile.triton('triton_red_fused_mean_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_26', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 459648, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_26(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1008
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 72)
    x1 = xindex // 72
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 72*r0_2 + 8064*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4s/c4sbukw6did2my4xuwx2mqesaj5rdz5gcbeqzsldengegfe6zbga.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %buf114 : Tensor "f32[2, 72, 1, 1, 7][504, 1, 1008, 1008, 72]cuda:0" = PlaceHolder[target=buf114]
#   %buf115 : Tensor "f32[2, 72, 1, 1][72, 1, 144, 144]cuda:0" = PlaceHolder[target=buf115]
#   %mean : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf115,%mean
triton_per_fused_mean_27 = async_compile.triton('triton_per_fused_mean_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5184, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_27(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 144
    r0_numel = 7
    R0_BLOCK: tl.constexpr = 8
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
    x0 = (xindex % 72)
    x1 = xindex // 72
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 72*r0_2 + 504*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 784.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/t2/ct23xggcwvmcpghtb5saemtrwfod5jn2yzi3sm7rxgh5tbeszukw.py
# Topologically Sorted Source Nodes: [scale, v, getitem, flatten_1, mul, y, y_1, scale_1, scale_2], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
# Source node to ATen node mapping:
#   flatten_1 => view_1
#   getitem => unsqueeze_44
#   mul => mul_78
#   scale => mean
#   scale_1 => unsqueeze_45, unsqueeze_46
#   scale_2 => relu_7
#   v => view
#   y => sum_1
#   y_1 => add_58
# Graph fragment:
#   %mean : Tensor "f32[2, 72, 1, 1][72, 1, 144, 144]cuda:0" = PlaceHolder[target=mean]
#   %primals_68 : Tensor "f32[24, 72, 1, 1][72, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_68]
#   %sum_1 : Tensor "f32[2, 24][24, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %primals_69 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=primals_69]
#   %mean : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   %view : Tensor "f32[2, 72][72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [2, 72]), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[2, 1, 72][72, 72, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view, 1), kwargs = {})
#   %view_1 : Tensor "f32[24, 72][72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_68, [24, 72]), kwargs = {})
#   %mul_78 : Tensor "f32[2, 24, 72][1728, 72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_44, %view_1), kwargs = {})
#   %sum_1 : Tensor "f32[2, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_78, [-1]), kwargs = {})
#   %add_58 : Tensor "f32[2, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_1, %primals_69), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[2, 24, 1][24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_58, 2), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[2, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_45, 3), kwargs = {})
#   %relu_7 : Tensor "f32[2, 24, 1, 1][24, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_46,), kwargs = {})
#   return %sum_1,%relu_7
triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_28 = async_compile.triton('triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_28', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 480, 'r0_': 7488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_28(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 72
    R0_BLOCK: tl.constexpr = 128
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
    x1 = xindex // 24
    x0 = (xindex % 24)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 72*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 72*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wv/cwvzovn3ht5yssaivqrtrqnscxt5qw4ypf7uhoo53nvqloo6xldw.py
# Topologically Sorted Source Nodes: [v_1, getitem_2, flatten_3, mul_1, y_2, y_3], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_3 => view_3
#   getitem_2 => unsqueeze_47
#   mul_1 => mul_79
#   v_1 => view_2
#   y_2 => sum_2
#   y_3 => add_59
# Graph fragment:
#   %relu_7 : Tensor "f32[2, 24, 1, 1][24, 1, 24, 24]cuda:0" = PlaceHolder[target=relu_7]
#   %primals_70 : Tensor "f32[72, 24, 1, 1][24, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_70]
#   %sum_2 : Tensor "f32[2, 72][72, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %primals_71 : Tensor "f32[72][1]cuda:0" = PlaceHolder[target=primals_71]
#   %view_2 : Tensor "f32[2, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_7, [2, 24]), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[2, 1, 24][24, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %view_3 : Tensor "f32[72, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_70, [72, 24]), kwargs = {})
#   %mul_79 : Tensor "f32[2, 72, 24][1728, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_47, %view_3), kwargs = {})
#   %sum_2 : Tensor "f32[2, 72][72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_79, [-1]), kwargs = {})
#   %add_59 : Tensor "f32[2, 72][72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_2, %primals_71), kwargs = {})
#   return %sum_2,%add_59
triton_per_fused_add_mul_sum_unsqueeze_view_29 = async_compile.triton('triton_per_fused_add_mul_sum_unsqueeze_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_sum_unsqueeze_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1440, 'r0_': 7104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_sum_unsqueeze_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 144
    r0_numel = 24
    R0_BLOCK: tl.constexpr = 32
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
    x1 = xindex // 72
    x0 = (xindex % 72)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 24*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 24*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pi/cpiv7ogs4jxxy3v5x4vjnuig5mjhrokrjqvub4scngsx22bu4mhd.py
# Topologically Sorted Source Nodes: [y_3, scale_3, scale_4, input_31], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_31 => mul_80
#   scale_3 => unsqueeze_48, unsqueeze_49
#   scale_4 => add_60, clamp_max_1, clamp_min_1, div_1
#   y_3 => add_59
# Graph fragment:
#   %add_59 : Tensor "f32[2, 72][72, 1]cuda:0" = PlaceHolder[target=add_59]
#   %relu_6 : Tensor "f32[2, 72, 28, 28][56448, 1, 2016, 72]cuda:0" = PlaceHolder[target=relu_6]
#   %add_59 : Tensor "f32[2, 72][72, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_2, %primals_71), kwargs = {})
#   %unsqueeze_48 : Tensor "f32[2, 72, 1][72, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_59, 2), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, 3), kwargs = {})
#   %add_60 : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_49, 3), kwargs = {})
#   %clamp_min_1 : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_60, 0), kwargs = {})
#   %clamp_max_1 : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 6), kwargs = {})
#   %div_1 : Tensor "f32[2, 72, 1, 1][72, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_1, 6), kwargs = {})
#   %mul_80 : Tensor "f32[2, 72, 28, 28][56448, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, %relu_6), kwargs = {})
#   return %mul_80
triton_poi_fused_add_hardsigmoid_mul_unsqueeze_30 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_unsqueeze_30', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_unsqueeze_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1355328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_unsqueeze_30(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 112896
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 72)
    x2 = xindex // 56448
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 72*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp8 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w5/cw5l7ilh5j4izmtnxhdnubdrrhfmgvct2hvrd3dpcnrm4sw4znp4.py
# Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_33 => var_mean_11
# Graph fragment:
#   %convolution_11 : Tensor "f32[2, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=convolution_11]
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_11, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf123,%buf124,%buf125
triton_red_fused__native_batch_norm_legit_functional_31 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_31', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 263360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_31(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 520
    r0_numel = 121
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 40
    x0 = (xindex % 40)
    tmp13_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 121*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 1568, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 40*(((r0_2 + 121*x1) % 1568))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.full([1, 1], 1.0, tl.float32)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp11 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp13_mean_next, tmp13_m2_next, tmp13_weight_next = triton_helpers.welford_combine(
            tmp13_mean, tmp13_m2, tmp13_weight,
            tmp10, tmp11, tmp12
        )
        tmp13_mean = tl.where(r0_mask & xmask, tmp13_mean_next, tmp13_mean)
        tmp13_m2 = tl.where(r0_mask & xmask, tmp13_m2_next, tmp13_m2)
        tmp13_weight = tl.where(r0_mask & xmask, tmp13_weight_next, tmp13_weight)
    tmp14, tmp15, tmp16 = triton_helpers.welford(tmp13_mean, tmp13_m2, tmp13_weight, 1)
    tmp13 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    tmp18 = tmp16[:, None]
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp17, xmask)
    tl.store(out_ptr2 + (x3), tmp18, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/aa/caattiztoghdwjcpyltfgi3rfdmsby32fluja4mddq7pvp3a5ke2.py
# Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_33 => add_62, add_63, add_64, mul_82, mul_83, mul_84, mul_85, mul_86, rsqrt_11, squeeze_33, squeeze_35, var_mean_11
# Graph fragment:
#   %buf123 : Tensor "f32[1, 40, 1, 1, 13][520, 1, 520, 520, 40]cuda:0" = PlaceHolder[target=buf123]
#   %buf124 : Tensor "f32[1, 40, 1, 1, 13][520, 1, 520, 520, 40]cuda:0" = PlaceHolder[target=buf124]
#   %buf125 : Tensor "f32[1, 40, 1, 1, 13][520, 1, 520, 520, 40]cuda:0" = PlaceHolder[target=buf125]
#   %buf127 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=buf127]
#   %getitem_23 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=getitem_23]
#   %copy__34 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=copy__34]
#   %add_63 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=add_63]
#   %copy__35 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=copy__35]
#   %add_64 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=add_64]
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_11, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_62 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 0.001), kwargs = {})
#   %rsqrt_11 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %squeeze_33 : Tensor "f32[40][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_23, [0, 2, 3]), kwargs = {})
#   %mul_82 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_33, 0.01), kwargs = {})
#   %mul_83 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_74, 0.99), kwargs = {})
#   %add_63 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %mul_83), kwargs = {})
#   %squeeze_35 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_22, [0, 2, 3]), kwargs = {})
#   %mul_84 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_35, 1.0006381620931717), kwargs = {})
#   %mul_85 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, 0.01), kwargs = {})
#   %mul_86 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_75, 0.99), kwargs = {})
#   %add_64 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %mul_86), kwargs = {})
#   %copy__34 : Tensor "f32[40][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_74, %add_63), kwargs = {})
#   %copy__35 : Tensor "f32[40][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_75, %add_64), kwargs = {})
#   return %getitem_23,%buf127,%rsqrt_11,%add_63,%buf576,%add_64,%buf579
triton_per_fused__native_batch_norm_legit_functional_copy__32 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__32', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 8160, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__32(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 40
    r0_numel = 13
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
    tmp0 = tl.load(in_ptr0 + (x0 + 40*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 40*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 40*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 1568.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zc/czcnaukdcas7tiiyf3j3i5fcc6x7x2szwbiyirdz5qjt2yxj6zqg.py
# Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_33 => add_62, add_65, mul_81, mul_87, rsqrt_11, sub_11, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, var_mean_11
# Graph fragment:
#   %convolution_11 : Tensor "f32[2, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=convolution_11]
#   %getitem_23 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf127 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=buf127]
#   %primals_76 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=primals_76]
#   %primals_77 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=primals_77]
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_11, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_62 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 0.001), kwargs = {})
#   %rsqrt_11 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %sub_11 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %getitem_23), kwargs = {})
#   %mul_81 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_11), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_76, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_87 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_77, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %add_65 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_53), kwargs = {})
#   return %add_65
triton_poi_fused__native_batch_norm_legit_functional_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_33', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 753280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 40)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1568.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uo/cuoxho2a4laqowihvfpceeodezdtej6mlc3uwgdzlpu2m2k3shwk.py
# Topologically Sorted Source Nodes: [input_35], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_35 => var_mean_12
# Graph fragment:
#   %convolution_12 : Tensor "f32[2, 120, 28, 28][94080, 1, 3360, 120]cuda:0" = PlaceHolder[target=convolution_12]
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_12, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf132,%buf133,%buf134
triton_red_fused__native_batch_norm_legit_functional_34 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_34', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 790080, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_34(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1560
    r0_numel = 121
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 120
    x0 = (xindex % 120)
    tmp13_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 121*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 1568, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 120*(((r0_2 + 121*x1) % 1568))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.full([1, 1], 1.0, tl.float32)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp11 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp13_mean_next, tmp13_m2_next, tmp13_weight_next = triton_helpers.welford_combine(
            tmp13_mean, tmp13_m2, tmp13_weight,
            tmp10, tmp11, tmp12
        )
        tmp13_mean = tl.where(r0_mask & xmask, tmp13_mean_next, tmp13_mean)
        tmp13_m2 = tl.where(r0_mask & xmask, tmp13_m2_next, tmp13_m2)
        tmp13_weight = tl.where(r0_mask & xmask, tmp13_weight_next, tmp13_weight)
    tmp14, tmp15, tmp16 = triton_helpers.welford(tmp13_mean, tmp13_m2, tmp13_weight, 1)
    tmp13 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    tmp18 = tmp16[:, None]
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp17, xmask)
    tl.store(out_ptr2 + (x3), tmp18, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ts/ctspwhrs3ry7zdj6ubdhhhespm3p2jnxutnbuxl2epkh3dibmldu.py
# Topologically Sorted Source Nodes: [input_35], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_35 => add_67, add_68, add_69, mul_89, mul_90, mul_91, mul_92, mul_93, rsqrt_12, squeeze_36, squeeze_38, var_mean_12
# Graph fragment:
#   %buf132 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf132]
#   %buf133 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf133]
#   %buf134 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf134]
#   %buf136 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=buf136]
#   %getitem_25 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=getitem_25]
#   %copy__37 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=copy__37]
#   %add_68 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=add_68]
#   %copy__38 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=copy__38]
#   %add_69 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=add_69]
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_12, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_67 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 0.001), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_67,), kwargs = {})
#   %squeeze_36 : Tensor "f32[120][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_25, [0, 2, 3]), kwargs = {})
#   %mul_89 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_36, 0.01), kwargs = {})
#   %mul_90 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_80, 0.99), kwargs = {})
#   %add_68 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %mul_90), kwargs = {})
#   %squeeze_38 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_24, [0, 2, 3]), kwargs = {})
#   %mul_91 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_38, 1.0006381620931717), kwargs = {})
#   %mul_92 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_91, 0.01), kwargs = {})
#   %mul_93 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_81, 0.99), kwargs = {})
#   %add_69 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_92, %mul_93), kwargs = {})
#   %copy__37 : Tensor "f32[120][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_80, %add_68), kwargs = {})
#   %copy__38 : Tensor "f32[120][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_81, %add_69), kwargs = {})
#   return %getitem_25,%buf136,%rsqrt_12,%add_68,%buf584,%add_69,%buf587
triton_per_fused__native_batch_norm_legit_functional_copy__35 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__35', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 24480, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__35(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 120
    r0_numel = 13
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
    tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 1568.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4l/c4llreckdytdkfxt4ay3hqu4d3vqzzqmnln34km6ahvibm4cwki7.py
# Topologically Sorted Source Nodes: [input_35, input_36], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_35 => add_67, add_70, mul_88, mul_94, rsqrt_12, sub_12, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, var_mean_12
#   input_36 => relu_8
# Graph fragment:
#   %convolution_12 : Tensor "f32[2, 120, 28, 28][94080, 1, 3360, 120]cuda:0" = PlaceHolder[target=convolution_12]
#   %getitem_25 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=getitem_25]
#   %buf136 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=buf136]
#   %primals_82 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_82]
#   %primals_83 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_83]
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_12, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_67 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 0.001), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_67,), kwargs = {})
#   %sub_12 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %getitem_25), kwargs = {})
#   %mul_88 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_82, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %mul_94 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_88, %unsqueeze_55), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_83, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %add_70 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_94, %unsqueeze_57), kwargs = {})
#   %relu_8 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_70,), kwargs = {})
#   return %relu_8
triton_poi_fused__native_batch_norm_legit_functional_relu_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_36', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2259840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_36(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 120)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1568.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kk/ckktwjbdvyxxxewoiknkkibwixpz5jo6xoxhib6hlfdbuyonvjsh.py
# Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_38 => add_72, add_73, add_74, mul_100, mul_96, mul_97, mul_98, mul_99, rsqrt_13, squeeze_39, squeeze_41, var_mean_13
# Graph fragment:
#   %buf141 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf141]
#   %buf142 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf142]
#   %buf143 : Tensor "f32[1, 120, 1, 1, 13][1560, 1, 1560, 1560, 120]cuda:0" = PlaceHolder[target=buf143]
#   %buf145 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=buf145]
#   %getitem_27 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=getitem_27]
#   %copy__40 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=copy__40]
#   %add_73 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=add_73]
#   %copy__41 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=copy__41]
#   %add_74 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=add_74]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_13, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_72 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 0.001), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_72,), kwargs = {})
#   %squeeze_39 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_27, [0, 2, 3]), kwargs = {})
#   %mul_96 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_39, 0.01), kwargs = {})
#   %mul_97 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_86, 0.99), kwargs = {})
#   %add_73 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_96, %mul_97), kwargs = {})
#   %squeeze_41 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_26, [0, 2, 3]), kwargs = {})
#   %mul_98 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_41, 1.0006381620931717), kwargs = {})
#   %mul_99 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, 0.01), kwargs = {})
#   %mul_100 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_87, 0.99), kwargs = {})
#   %add_74 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %mul_100), kwargs = {})
#   %copy__40 : Tensor "f32[120][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_86, %add_73), kwargs = {})
#   %copy__41 : Tensor "f32[120][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_87, %add_74), kwargs = {})
#   return %getitem_27,%buf145,%rsqrt_13,%add_73,%buf592,%add_74,%buf595
triton_per_fused__native_batch_norm_legit_functional_copy__37 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__37', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 23520, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__37(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 120
    r0_numel = 13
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
    tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 1568.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ql/cqlyawvt3lr5mfdmuthum4apilwo6ohgavsnzmkx3slgv6wrabah.py
# Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
# Source node to ATen node mapping:
#   input_38 => add_75, mul_101, mul_95, sub_13, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61
#   input_39 => relu_9
# Graph fragment:
#   %convolution_13 : Tensor "f32[2, 120, 28, 28][94080, 1, 3360, 120]cuda:0" = PlaceHolder[target=convolution_13]
#   %getitem_27 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=getitem_27]
#   %rsqrt_13 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=rsqrt_13]
#   %primals_88 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_88]
#   %primals_89 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_89]
#   %sub_13 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %getitem_27), kwargs = {})
#   %mul_95 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_88, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_101 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_95, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_89, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %add_75 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_61), kwargs = {})
#   %relu_9 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_75,), kwargs = {})
#   return %relu_9
triton_poi_fused__native_batch_norm_legit_functional_relu_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_relu_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_relu_38', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2259840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_relu_38(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 120)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s7/cs7zd3rabey625ltpsqiqmbsykvgudhzoph2odqfsmofkxhznxga.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %relu_9 : Tensor "f32[2, 120, 28, 28][94080, 1, 3360, 120]cuda:0" = PlaceHolder[target=relu_9]
#   %mean_1 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_9, [-1, -2], True), kwargs = {})
#   return %buf149
triton_red_fused_mean_39 = async_compile.triton('triton_red_fused_mean_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_39', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 766080, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_39(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1680
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 120)
    x1 = xindex // 120
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_2 + 13440*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nc/cnc6shoqlocecjfwnpjpso34nsexbvhzjyo46654bo6woinxlbwn.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %buf149 : Tensor "f32[2, 120, 1, 1, 7][840, 1, 1680, 1680, 120]cuda:0" = PlaceHolder[target=buf149]
#   %buf150 : Tensor "f32[2, 120, 1, 1][120, 1, 240, 240]cuda:0" = PlaceHolder[target=buf150]
#   %mean_1 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_9, [-1, -2], True), kwargs = {})
#   return %buf150,%mean_1
triton_per_fused_mean_40 = async_compile.triton('triton_per_fused_mean_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 8640, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_40(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 7
    R0_BLOCK: tl.constexpr = 8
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
    x0 = (xindex % 120)
    x1 = xindex // 120
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_2 + 840*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 784.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pk/cpkrz3py4f2osfyc5yibrqt3tby62rjasjpyjr7dfiddtevw7wou.py
# Topologically Sorted Source Nodes: [scale_5, v_2, getitem_4, flatten_5, mul_3, y_4, y_5, scale_6, scale_7], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
# Source node to ATen node mapping:
#   flatten_5 => view_5
#   getitem_4 => unsqueeze_62
#   mul_3 => mul_102
#   scale_5 => mean_1
#   scale_6 => unsqueeze_63, unsqueeze_64
#   scale_7 => relu_10
#   v_2 => view_4
#   y_4 => sum_3
#   y_5 => add_76
# Graph fragment:
#   %mean_1 : Tensor "f32[2, 120, 1, 1][120, 1, 240, 240]cuda:0" = PlaceHolder[target=mean_1]
#   %primals_90 : Tensor "f32[32, 120, 1, 1][120, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_90]
#   %sum_3 : Tensor "f32[2, 32][32, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %primals_91 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=primals_91]
#   %mean_1 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_9, [-1, -2], True), kwargs = {})
#   %view_4 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [2, 120]), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[2, 1, 120][120, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_4, 1), kwargs = {})
#   %view_5 : Tensor "f32[32, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_90, [32, 120]), kwargs = {})
#   %mul_102 : Tensor "f32[2, 32, 120][3840, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_62, %view_5), kwargs = {})
#   %sum_3 : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_102, [-1]), kwargs = {})
#   %add_76 : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_3, %primals_91), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_76, 2), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[2, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_63, 3), kwargs = {})
#   %relu_10 : Tensor "f32[2, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_64,), kwargs = {})
#   return %sum_3,%relu_10
triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41 = async_compile.triton('triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 640, 'r0_': 16320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
    r0_numel = 120
    R0_BLOCK: tl.constexpr = 128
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
    x1 = xindex // 32
    x0 = (xindex % 32)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 120*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c7/cc7zcf5exooqocekadab7il2hpna2csscnr2owf557fbm7cjkj4n.py
# Topologically Sorted Source Nodes: [v_3, getitem_6, flatten_7, mul_4, y_6, y_7], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_7 => view_7
#   getitem_6 => unsqueeze_65
#   mul_4 => mul_103
#   v_3 => view_6
#   y_6 => sum_4
#   y_7 => add_77
# Graph fragment:
#   %relu_10 : Tensor "f32[2, 32, 1, 1][32, 1, 32, 32]cuda:0" = PlaceHolder[target=relu_10]
#   %primals_92 : Tensor "f32[120, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_92]
#   %sum_4 : Tensor "f32[2, 120][120, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %primals_93 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_93]
#   %view_6 : Tensor "f32[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_10, [2, 32]), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[2, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_6, 1), kwargs = {})
#   %view_7 : Tensor "f32[120, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_92, [120, 32]), kwargs = {})
#   %mul_103 : Tensor "f32[2, 120, 32][3840, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_65, %view_7), kwargs = {})
#   %sum_4 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_103, [-1]), kwargs = {})
#   %add_77 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, %primals_93), kwargs = {})
#   return %sum_4,%add_77
triton_per_fused_add_mul_sum_unsqueeze_view_42 = async_compile.triton('triton_per_fused_add_mul_sum_unsqueeze_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_sum_unsqueeze_view_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2400, 'r0_': 15616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_sum_unsqueeze_view_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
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
    x1 = xindex // 120
    x0 = (xindex % 120)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 32*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 32*x0), xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ew/cewgjsfj2ajtssh7ouha7folcyvmtet7wy76wobgt5xmwne553zc.py
# Topologically Sorted Source Nodes: [y_7, scale_8, scale_9, input_40], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_40 => mul_104
#   scale_8 => unsqueeze_66, unsqueeze_67
#   scale_9 => add_78, clamp_max_2, clamp_min_2, div_2
#   y_7 => add_77
# Graph fragment:
#   %add_77 : Tensor "f32[2, 120][120, 1]cuda:0" = PlaceHolder[target=add_77]
#   %relu_9 : Tensor "f32[2, 120, 28, 28][94080, 1, 3360, 120]cuda:0" = PlaceHolder[target=relu_9]
#   %add_77 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, %primals_93), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[2, 120, 1][120, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_77, 2), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, 3), kwargs = {})
#   %add_78 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_67, 3), kwargs = {})
#   %clamp_min_2 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_78, 0), kwargs = {})
#   %clamp_max_2 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 6), kwargs = {})
#   %div_2 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_2, 6), kwargs = {})
#   %mul_104 : Tensor "f32[2, 120, 28, 28][94080, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, %relu_9), kwargs = {})
#   return %mul_104
triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2258880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 120)
    x2 = xindex // 94080
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 120*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp8 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/k7/ck7eplklixijrrkqudlnprvo43jrof56d4uyxn24zovobzbhxi5i.py
# Topologically Sorted Source Nodes: [input_42, result_2], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
# Source node to ATen node mapping:
#   input_42 => add_80, add_83, mul_105, mul_111, rsqrt_14, sub_14, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, var_mean_14
#   result_2 => add_84
# Graph fragment:
#   %convolution_14 : Tensor "f32[2, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=convolution_14]
#   %getitem_29 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=getitem_29]
#   %buf162 : Tensor "f32[1, 40, 1, 1][40, 1, 40, 40]cuda:0" = PlaceHolder[target=buf162]
#   %primals_98 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=primals_98]
#   %primals_99 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=primals_99]
#   %add_65 : Tensor "f32[2, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=add_65]
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_14, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_80 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 0.001), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 40, 1, 1][40, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %sub_14 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %getitem_29), kwargs = {})
#   %mul_105 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_98, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_111 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_105, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_99, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_83 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_111, %unsqueeze_71), kwargs = {})
#   %add_84 : Tensor "f32[2, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_83, %add_65), kwargs = {})
#   return %add_84
triton_poi_fused__native_batch_norm_legit_functional_add_44 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_add_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_add_44', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1004160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_add_44(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 40)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1568.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ug/cugw4gs5oi2jzxwwfrym2sewbhmsycddtrog5pc6ob33v5jek7ov.py
# Topologically Sorted Source Nodes: [input_53], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_53 => var_mean_18
# Graph fragment:
#   %convolution_18 : Tensor "f32[2, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=convolution_18]
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_18, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf202,%buf203,%buf204
triton_red_fused__native_batch_norm_legit_functional_45 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_45', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 1580160, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_45(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3120
    r0_numel = 121
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 240
    x0 = (xindex % 240)
    tmp13_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp13_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 121*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 1568, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 240*(((r0_2 + 121*x1) % 1568))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.full([1, 1], 0.0, tl.float32)
        tmp5 = tl.full(tmp4.shape, 0, tmp4.dtype)
        tmp6 = tl.where(tmp2, tmp4, tmp5)
        tmp7 = tl.full([1, 1], 1.0, tl.float32)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp11 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
        tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp13_mean_next, tmp13_m2_next, tmp13_weight_next = triton_helpers.welford_combine(
            tmp13_mean, tmp13_m2, tmp13_weight,
            tmp10, tmp11, tmp12
        )
        tmp13_mean = tl.where(r0_mask & xmask, tmp13_mean_next, tmp13_mean)
        tmp13_m2 = tl.where(r0_mask & xmask, tmp13_m2_next, tmp13_m2)
        tmp13_weight = tl.where(r0_mask & xmask, tmp13_weight_next, tmp13_weight)
    tmp14, tmp15, tmp16 = triton_helpers.welford(tmp13_mean, tmp13_m2, tmp13_weight, 1)
    tmp13 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    tmp18 = tmp16[:, None]
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp17, xmask)
    tl.store(out_ptr2 + (x3), tmp18, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ca/ccahkc2ywkreubaiy5qg2ftdogfsbhend2epjdfu5yxn5eojlqoq.py
# Topologically Sorted Source Nodes: [input_53], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_53 => add_105, add_106, add_107, mul_137, mul_138, mul_139, mul_140, mul_141, rsqrt_18, squeeze_54, squeeze_56, var_mean_18
# Graph fragment:
#   %buf202 : Tensor "f32[1, 240, 1, 1, 13][3120, 1, 3120, 3120, 240]cuda:0" = PlaceHolder[target=buf202]
#   %buf203 : Tensor "f32[1, 240, 1, 1, 13][3120, 1, 3120, 3120, 240]cuda:0" = PlaceHolder[target=buf203]
#   %buf204 : Tensor "f32[1, 240, 1, 1, 13][3120, 1, 3120, 3120, 240]cuda:0" = PlaceHolder[target=buf204]
#   %buf206 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf206]
#   %getitem_37 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=getitem_37]
#   %copy__55 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=copy__55]
#   %add_106 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=add_106]
#   %copy__56 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=copy__56]
#   %add_107 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=add_107]
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_18, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_105 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 0.001), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_105,), kwargs = {})
#   %squeeze_54 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_37, [0, 2, 3]), kwargs = {})
#   %mul_137 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_54, 0.01), kwargs = {})
#   %mul_138 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_124, 0.99), kwargs = {})
#   %add_106 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_137, %mul_138), kwargs = {})
#   %squeeze_56 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_36, [0, 2, 3]), kwargs = {})
#   %mul_139 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_56, 1.0006381620931717), kwargs = {})
#   %mul_140 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_139, 0.01), kwargs = {})
#   %mul_141 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_125, 0.99), kwargs = {})
#   %add_107 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_140, %mul_141), kwargs = {})
#   %copy__55 : Tensor "f32[240][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_124, %add_106), kwargs = {})
#   %copy__56 : Tensor "f32[240][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_125, %add_107), kwargs = {})
#   return %getitem_37,%buf206,%rsqrt_18,%add_106,%buf632,%add_107,%buf635
triton_per_fused__native_batch_norm_legit_functional_copy__46 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 16},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__46', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 47040, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__46(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 13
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
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 1568.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0006381620931717, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jj/cjjrooj2wimkgyyx5qgjx36dri4h6ysijb7x6zlgq3qu6lkcctk6.py
# Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_53 => add_108, mul_136, mul_142, sub_18, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93
#   input_54 => add_109, clamp_max_4, clamp_min_4, div_4, mul_143
# Graph fragment:
#   %convolution_18 : Tensor "f32[2, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=convolution_18]
#   %getitem_37 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=getitem_37]
#   %rsqrt_18 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=rsqrt_18]
#   %primals_126 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=primals_126]
#   %primals_127 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=primals_127]
#   %add_108 : Tensor "f32[2, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=add_108]
#   %sub_18 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %getitem_37), kwargs = {})
#   %mul_136 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_126, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_142 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_136, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_127, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %add_108 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_142, %unsqueeze_93), kwargs = {})
#   %add_109 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_108, 3), kwargs = {})
#   %clamp_min_4 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_109, 0), kwargs = {})
#   %clamp_max_4 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_4, 6), kwargs = {})
#   %mul_143 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_108, %clamp_max_4), kwargs = {})
#   %div_4 : Tensor "f32[2, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_143, 6), kwargs = {})
#   return %add_108,%div_4
triton_poi_fused__native_batch_norm_legit_functional_hardswish_47 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_47', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4519680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_47(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 376320
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/id/cidcqusyd36z42ydke6ukfu3gkm4ieu27hl6xay4d6tuxn5a6dos.py
# Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_56 => var_mean_19
# Graph fragment:
#   %convolution_19 : Tensor "f32[2, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=convolution_19]
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_19, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf212,%buf213,%buf214
triton_red_fused__native_batch_norm_legit_functional_48 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_48', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 399360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_48(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 240)
    x1 = xindex // 240
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_2 + 23520*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nk/cnkfqv37qfcwyfcqcf5oz2khejxo4vr54o6rpzabjaqxecv6ja6s.py
# Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_56 => add_111, add_112, add_113, mul_145, mul_146, mul_147, mul_148, mul_149, rsqrt_19, squeeze_57, squeeze_59, var_mean_19
# Graph fragment:
#   %buf212 : Tensor "f32[1, 240, 1, 1, 4][960, 1, 960, 960, 240]cuda:0" = PlaceHolder[target=buf212]
#   %buf213 : Tensor "f32[1, 240, 1, 1, 4][960, 1, 960, 960, 240]cuda:0" = PlaceHolder[target=buf213]
#   %buf214 : Tensor "f32[1, 240, 1, 1, 4][960, 1, 960, 960, 240]cuda:0" = PlaceHolder[target=buf214]
#   %buf216 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf216]
#   %getitem_39 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=getitem_39]
#   %copy__58 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=copy__58]
#   %add_112 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=add_112]
#   %copy__59 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=copy__59]
#   %add_113 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=add_113]
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_19, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_111 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_38, 0.001), kwargs = {})
#   %rsqrt_19 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %squeeze_57 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_39, [0, 2, 3]), kwargs = {})
#   %mul_145 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_57, 0.01), kwargs = {})
#   %mul_146 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_130, 0.99), kwargs = {})
#   %add_112 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_145, %mul_146), kwargs = {})
#   %squeeze_59 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_38, [0, 2, 3]), kwargs = {})
#   %mul_147 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_59, 1.0025575447570332), kwargs = {})
#   %mul_148 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, 0.01), kwargs = {})
#   %mul_149 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_131, 0.99), kwargs = {})
#   %add_113 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %mul_149), kwargs = {})
#   %copy__58 : Tensor "f32[240][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_130, %add_112), kwargs = {})
#   %copy__59 : Tensor "f32[240][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_131, %add_113), kwargs = {})
#   return %getitem_39,%buf216,%rsqrt_19,%add_112,%buf640,%add_113,%buf643
triton_per_fused__native_batch_norm_legit_functional_copy__49 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__49', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 21120, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__49(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z2/cz24fkmeglkwm6a56yzqojjtbzldfary3lic4iozfvcqlxl65chw.py
# Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_56 => add_114, mul_144, mul_150, sub_19, unsqueeze_94, unsqueeze_95, unsqueeze_96, unsqueeze_97
#   input_57 => add_115, clamp_max_5, clamp_min_5, div_5, mul_151
# Graph fragment:
#   %convolution_19 : Tensor "f32[2, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=convolution_19]
#   %getitem_39 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=getitem_39]
#   %rsqrt_19 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=rsqrt_19]
#   %primals_132 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=primals_132]
#   %primals_133 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=primals_133]
#   %add_114 : Tensor "f32[2, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=add_114]
#   %sub_19 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_19, %getitem_39), kwargs = {})
#   %mul_144 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_132, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %mul_150 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_144, %unsqueeze_95), kwargs = {})
#   %unsqueeze_96 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_133, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %add_114 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_150, %unsqueeze_97), kwargs = {})
#   %add_115 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_114, 3), kwargs = {})
#   %clamp_min_5 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_115, 0), kwargs = {})
#   %clamp_max_5 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_5, 6), kwargs = {})
#   %mul_151 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_114, %clamp_max_5), kwargs = {})
#   %div_5 : Tensor "f32[2, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_151, 6), kwargs = {})
#   return %add_114,%div_5
triton_poi_fused__native_batch_norm_legit_functional_hardswish_50 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1132800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 94080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4l/c4lh4ozbxomvney3ivrvz6rktj434lexiwmdj34ggg4ebdcgnpoc.py
# Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_59 => var_mean_20
# Graph fragment:
#   %convolution_20 : Tensor "f32[2, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=convolution_20]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_20, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf222,%buf223,%buf224
triton_red_fused__native_batch_norm_legit_functional_51 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 512, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_51', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 133120, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_51(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 320
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 80)
    x1 = xindex // 80
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 80*r0_2 + 7840*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5h/c5hsised2f5nwge32ovt42vygzeaen4o62llzgu2373v5ikfxisw.py
# Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_59 => add_117, add_118, add_119, mul_153, mul_154, mul_155, mul_156, mul_157, rsqrt_20, squeeze_60, squeeze_62, var_mean_20
# Graph fragment:
#   %buf222 : Tensor "f32[1, 80, 1, 1, 4][320, 1, 320, 320, 80]cuda:0" = PlaceHolder[target=buf222]
#   %buf223 : Tensor "f32[1, 80, 1, 1, 4][320, 1, 320, 320, 80]cuda:0" = PlaceHolder[target=buf223]
#   %buf224 : Tensor "f32[1, 80, 1, 1, 4][320, 1, 320, 320, 80]cuda:0" = PlaceHolder[target=buf224]
#   %buf226 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=buf226]
#   %getitem_41 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=getitem_41]
#   %copy__61 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=copy__61]
#   %add_118 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=add_118]
#   %copy__62 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=copy__62]
#   %add_119 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=add_119]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_20, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_117 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_40, 0.001), kwargs = {})
#   %rsqrt_20 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_117,), kwargs = {})
#   %squeeze_60 : Tensor "f32[80][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_41, [0, 2, 3]), kwargs = {})
#   %mul_153 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_60, 0.01), kwargs = {})
#   %mul_154 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_136, 0.99), kwargs = {})
#   %add_118 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_153, %mul_154), kwargs = {})
#   %squeeze_62 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_40, [0, 2, 3]), kwargs = {})
#   %mul_155 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_62, 1.0025575447570332), kwargs = {})
#   %mul_156 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_155, 0.01), kwargs = {})
#   %mul_157 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_137, 0.99), kwargs = {})
#   %add_119 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_156, %mul_157), kwargs = {})
#   %copy__61 : Tensor "f32[80][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_136, %add_118), kwargs = {})
#   %copy__62 : Tensor "f32[80][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_137, %add_119), kwargs = {})
#   return %getitem_41,%buf226,%rsqrt_20,%add_118,%buf648,%add_119,%buf651
triton_per_fused__native_batch_norm_legit_functional_copy__52 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__52', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__52', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 7680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__52(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 80
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 80*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 80*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 80*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/te/ctekufxqxxmzetjfgeh4z3vv6sh4a7kjwnohkn52ipcuyr4wv3vi.py
# Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_59 => add_117, add_120, mul_152, mul_158, rsqrt_20, sub_20, unsqueeze_100, unsqueeze_101, unsqueeze_98, unsqueeze_99, var_mean_20
# Graph fragment:
#   %convolution_20 : Tensor "f32[2, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=convolution_20]
#   %getitem_41 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=getitem_41]
#   %buf226 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=buf226]
#   %primals_138 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=primals_138]
#   %primals_139 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=primals_139]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_20, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_117 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_40, 0.001), kwargs = {})
#   %rsqrt_20 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_117,), kwargs = {})
#   %sub_20 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_20, %getitem_41), kwargs = {})
#   %mul_152 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_20), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_138, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_158 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_152, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_139, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %add_120 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, %unsqueeze_101), kwargs = {})
#   return %add_120
triton_poi_fused__native_batch_norm_legit_functional_53 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_53', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_53', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 377600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_53(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 392.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i6/ci6aysxnk52bwg7hkggn6fsptibty5eeglexmj7qeyp2wuv4s2xf.py
# Topologically Sorted Source Nodes: [input_61], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_61 => var_mean_21
# Graph fragment:
#   %convolution_21 : Tensor "f32[2, 200, 14, 14][39200, 1, 2800, 200]cuda:0" = PlaceHolder[target=convolution_21]
#   %var_mean_21 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_21, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf231,%buf232,%buf233
triton_red_fused__native_batch_norm_legit_functional_54 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_54', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_54', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 332800, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_54(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 800
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 200)
    x1 = xindex // 200
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 200*r0_2 + 19600*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/63/c63dp5jviyrxmf2y5b2kkcw64n75ycoyohmgp4svfqvue44igjm3.py
# Topologically Sorted Source Nodes: [input_61], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_61 => add_122, add_123, add_124, mul_160, mul_161, mul_162, mul_163, mul_164, rsqrt_21, squeeze_63, squeeze_65, var_mean_21
# Graph fragment:
#   %buf231 : Tensor "f32[1, 200, 1, 1, 4][800, 1, 800, 800, 200]cuda:0" = PlaceHolder[target=buf231]
#   %buf232 : Tensor "f32[1, 200, 1, 1, 4][800, 1, 800, 800, 200]cuda:0" = PlaceHolder[target=buf232]
#   %buf233 : Tensor "f32[1, 200, 1, 1, 4][800, 1, 800, 800, 200]cuda:0" = PlaceHolder[target=buf233]
#   %buf235 : Tensor "f32[1, 200, 1, 1][200, 1, 200, 200]cuda:0" = PlaceHolder[target=buf235]
#   %getitem_43 : Tensor "f32[1, 200, 1, 1][200, 1, 200, 200]cuda:0" = PlaceHolder[target=getitem_43]
#   %copy__64 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=copy__64]
#   %add_123 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=add_123]
#   %copy__65 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=copy__65]
#   %add_124 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=add_124]
#   %var_mean_21 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_21, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_122 : Tensor "f32[1, 200, 1, 1][200, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 0.001), kwargs = {})
#   %rsqrt_21 : Tensor "f32[1, 200, 1, 1][200, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_122,), kwargs = {})
#   %squeeze_63 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_43, [0, 2, 3]), kwargs = {})
#   %mul_160 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_63, 0.01), kwargs = {})
#   %mul_161 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_142, 0.99), kwargs = {})
#   %add_123 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_160, %mul_161), kwargs = {})
#   %squeeze_65 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_42, [0, 2, 3]), kwargs = {})
#   %mul_162 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_65, 1.0025575447570332), kwargs = {})
#   %mul_163 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_162, 0.01), kwargs = {})
#   %mul_164 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_143, 0.99), kwargs = {})
#   %add_124 : Tensor "f32[200][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_163, %mul_164), kwargs = {})
#   %copy__64 : Tensor "f32[200][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_142, %add_123), kwargs = {})
#   %copy__65 : Tensor "f32[200][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_143, %add_124), kwargs = {})
#   return %getitem_43,%buf235,%rsqrt_21,%add_123,%buf656,%add_124,%buf659
triton_per_fused__native_batch_norm_legit_functional_copy__55 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__55', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__55', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 17600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__55(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 200
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 200*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 200*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 200*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vv/cvvyrptjyxtmuv5fgutwb4344s4x7nm5smqbewr5rxr7uzrzaomv.py
# Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_61 => add_125, mul_159, mul_165, sub_21, unsqueeze_102, unsqueeze_103, unsqueeze_104, unsqueeze_105
#   input_62 => add_126, clamp_max_6, clamp_min_6, div_6, mul_166
# Graph fragment:
#   %convolution_21 : Tensor "f32[2, 200, 14, 14][39200, 1, 2800, 200]cuda:0" = PlaceHolder[target=convolution_21]
#   %getitem_43 : Tensor "f32[1, 200, 1, 1][200, 1, 200, 200]cuda:0" = PlaceHolder[target=getitem_43]
#   %rsqrt_21 : Tensor "f32[1, 200, 1, 1][200, 1, 200, 200]cuda:0" = PlaceHolder[target=rsqrt_21]
#   %primals_144 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=primals_144]
#   %primals_145 : Tensor "f32[200][1]cuda:0" = PlaceHolder[target=primals_145]
#   %add_125 : Tensor "f32[2, 200, 14, 14][39200, 1, 2800, 200]cuda:0" = PlaceHolder[target=add_125]
#   %sub_21 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %getitem_43), kwargs = {})
#   %mul_159 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %rsqrt_21), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[200, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_144, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[200, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %mul_165 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_159, %unsqueeze_103), kwargs = {})
#   %unsqueeze_104 : Tensor "f32[200, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_145, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[200, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %add_125 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_165, %unsqueeze_105), kwargs = {})
#   %add_126 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_125, 3), kwargs = {})
#   %clamp_min_6 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_126, 0), kwargs = {})
#   %clamp_max_6 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_6, 6), kwargs = {})
#   %mul_166 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_125, %clamp_max_6), kwargs = {})
#   %div_6 : Tensor "f32[2, 200, 14, 14][39200, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_166, 6), kwargs = {})
#   return %add_125,%div_6
triton_poi_fused__native_batch_norm_legit_functional_hardswish_56 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_56', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_56', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 944000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_56(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 78400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 200)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m3/cm36lu4u6kotpqmwzqej5lxo7qnlmqejdy4yrk2v6ckuhekuhjyb.py
# Topologically Sorted Source Nodes: [input_67, result_4], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
# Source node to ATen node mapping:
#   input_67 => add_134, add_137, mul_175, mul_181, rsqrt_23, sub_23, unsqueeze_110, unsqueeze_111, unsqueeze_112, unsqueeze_113, var_mean_23
#   result_4 => add_138
# Graph fragment:
#   %convolution_23 : Tensor "f32[2, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=convolution_23]
#   %getitem_47 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=getitem_47]
#   %buf255 : Tensor "f32[1, 80, 1, 1][80, 1, 80, 80]cuda:0" = PlaceHolder[target=buf255]
#   %primals_156 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=primals_156]
#   %primals_157 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=primals_157]
#   %add_120 : Tensor "f32[2, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=add_120]
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_23, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_134 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 0.001), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_134,), kwargs = {})
#   %sub_23 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_23, %getitem_47), kwargs = {})
#   %mul_175 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_156, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %mul_181 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_175, %unsqueeze_111), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_157, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %add_137 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_181, %unsqueeze_113), kwargs = {})
#   %add_138 : Tensor "f32[2, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_137, %add_120), kwargs = {})
#   return %add_138
triton_poi_fused__native_batch_norm_legit_functional_add_57 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_add_57', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_add_57', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 503040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_add_57(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 392.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e3/ce32ffv6qgsizqotlnvdlvrrgwr6xyznvrwrd6yp2hz5pzcoffv4.py
# Topologically Sorted Source Nodes: [input_69], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_69 => var_mean_24
# Graph fragment:
#   %convolution_24 : Tensor "f32[2, 184, 14, 14][36064, 1, 2576, 184]cuda:0" = PlaceHolder[target=convolution_24]
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_24, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf260,%buf261,%buf262
triton_red_fused__native_batch_norm_legit_functional_58 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_58', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_58', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 306176, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_58(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 736
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 184)
    x1 = xindex // 184
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 184*r0_2 + 18032*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/a4/ca4d22woy4hdm4m52gvbiozpvmgj37kcp2c7hsdtu3ejrs6fz7lr.py
# Topologically Sorted Source Nodes: [input_69], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_69 => add_140, add_141, add_142, mul_183, mul_184, mul_185, mul_186, mul_187, rsqrt_24, squeeze_72, squeeze_74, var_mean_24
# Graph fragment:
#   %buf260 : Tensor "f32[1, 184, 1, 1, 4][736, 1, 736, 736, 184]cuda:0" = PlaceHolder[target=buf260]
#   %buf261 : Tensor "f32[1, 184, 1, 1, 4][736, 1, 736, 736, 184]cuda:0" = PlaceHolder[target=buf261]
#   %buf262 : Tensor "f32[1, 184, 1, 1, 4][736, 1, 736, 736, 184]cuda:0" = PlaceHolder[target=buf262]
#   %buf264 : Tensor "f32[1, 184, 1, 1][184, 1, 184, 184]cuda:0" = PlaceHolder[target=buf264]
#   %getitem_49 : Tensor "f32[1, 184, 1, 1][184, 1, 184, 184]cuda:0" = PlaceHolder[target=getitem_49]
#   %copy__73 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=copy__73]
#   %add_141 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=add_141]
#   %copy__74 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=copy__74]
#   %add_142 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=add_142]
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_24, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_140 : Tensor "f32[1, 184, 1, 1][184, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_48, 0.001), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 184, 1, 1][184, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_140,), kwargs = {})
#   %squeeze_72 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_49, [0, 2, 3]), kwargs = {})
#   %mul_183 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_72, 0.01), kwargs = {})
#   %mul_184 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_160, 0.99), kwargs = {})
#   %add_141 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_183, %mul_184), kwargs = {})
#   %squeeze_74 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_48, [0, 2, 3]), kwargs = {})
#   %mul_185 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_74, 1.0025575447570332), kwargs = {})
#   %mul_186 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_185, 0.01), kwargs = {})
#   %mul_187 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_161, 0.99), kwargs = {})
#   %add_142 : Tensor "f32[184][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_186, %mul_187), kwargs = {})
#   %copy__73 : Tensor "f32[184][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_160, %add_141), kwargs = {})
#   %copy__74 : Tensor "f32[184][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_161, %add_142), kwargs = {})
#   return %getitem_49,%buf264,%rsqrt_24,%add_141,%buf680,%add_142,%buf683
triton_per_fused__native_batch_norm_legit_functional_copy__59 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__59', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__59', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 16192, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__59(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 184
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 184*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 184*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 184*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yw/cywxobga5zht5kuavm5nuf63m7bchlhhntor7p3x36yak4oti6vb.py
# Topologically Sorted Source Nodes: [input_69, input_70], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_69 => add_143, mul_182, mul_188, sub_24, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117
#   input_70 => add_144, clamp_max_8, clamp_min_8, div_8, mul_189
# Graph fragment:
#   %convolution_24 : Tensor "f32[2, 184, 14, 14][36064, 1, 2576, 184]cuda:0" = PlaceHolder[target=convolution_24]
#   %getitem_49 : Tensor "f32[1, 184, 1, 1][184, 1, 184, 184]cuda:0" = PlaceHolder[target=getitem_49]
#   %rsqrt_24 : Tensor "f32[1, 184, 1, 1][184, 1, 184, 184]cuda:0" = PlaceHolder[target=rsqrt_24]
#   %primals_162 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=primals_162]
#   %primals_163 : Tensor "f32[184][1]cuda:0" = PlaceHolder[target=primals_163]
#   %add_143 : Tensor "f32[2, 184, 14, 14][36064, 1, 2576, 184]cuda:0" = PlaceHolder[target=add_143]
#   %sub_24 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %getitem_49), kwargs = {})
#   %mul_182 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[184, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_162, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[184, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_188 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_182, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[184, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_163, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[184, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %add_143 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_188, %unsqueeze_117), kwargs = {})
#   %add_144 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_143, 3), kwargs = {})
#   %clamp_min_8 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_144, 0), kwargs = {})
#   %clamp_max_8 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_8, 6), kwargs = {})
#   %mul_189 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_143, %clamp_max_8), kwargs = {})
#   %div_8 : Tensor "f32[2, 184, 14, 14][36064, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_189, 6), kwargs = {})
#   return %add_143,%div_8
triton_poi_fused__native_batch_norm_legit_functional_hardswish_60 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_60', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 868480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_60(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 72128
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 184)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4n/c4nxizvmwedarpyihfqqb2mrngnxacejqra3yk7nhzdulsfl2k2b.py
# Topologically Sorted Source Nodes: [input_85], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_85 => var_mean_30
# Graph fragment:
#   %convolution_30 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=convolution_30]
#   %var_mean_30 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_30, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf318,%buf319,%buf320
triton_red_fused__native_batch_norm_legit_functional_61 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_61', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_61', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 798720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_61(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 480)
    x1 = xindex // 480
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_2 + 47040*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cc/cccuq42nhrbhchxgbqb5uofytakhjmzfsubk3opnycowjqokf37w.py
# Topologically Sorted Source Nodes: [input_85], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_85 => add_176, add_177, add_178, mul_229, mul_230, mul_231, mul_232, mul_233, rsqrt_30, squeeze_90, squeeze_92, var_mean_30
# Graph fragment:
#   %buf318 : Tensor "f32[1, 480, 1, 1, 4][1920, 1, 1920, 1920, 480]cuda:0" = PlaceHolder[target=buf318]
#   %buf319 : Tensor "f32[1, 480, 1, 1, 4][1920, 1, 1920, 1920, 480]cuda:0" = PlaceHolder[target=buf319]
#   %buf320 : Tensor "f32[1, 480, 1, 1, 4][1920, 1, 1920, 1920, 480]cuda:0" = PlaceHolder[target=buf320]
#   %buf322 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=buf322]
#   %getitem_61 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=getitem_61]
#   %copy__91 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=copy__91]
#   %add_177 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=add_177]
#   %copy__92 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=copy__92]
#   %add_178 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=add_178]
#   %var_mean_30 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_30, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_176 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_60, 0.001), kwargs = {})
#   %rsqrt_30 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_176,), kwargs = {})
#   %squeeze_90 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_61, [0, 2, 3]), kwargs = {})
#   %mul_229 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_90, 0.01), kwargs = {})
#   %mul_230 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_196, 0.99), kwargs = {})
#   %add_177 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_229, %mul_230), kwargs = {})
#   %squeeze_92 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_60, [0, 2, 3]), kwargs = {})
#   %mul_231 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_92, 1.0025575447570332), kwargs = {})
#   %mul_232 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_231, 0.01), kwargs = {})
#   %mul_233 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_197, 0.99), kwargs = {})
#   %add_178 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_232, %mul_233), kwargs = {})
#   %copy__91 : Tensor "f32[480][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_196, %add_177), kwargs = {})
#   %copy__92 : Tensor "f32[480][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_197, %add_178), kwargs = {})
#   return %getitem_61,%buf322,%rsqrt_30,%add_177,%buf728,%add_178,%buf731
triton_per_fused__native_batch_norm_legit_functional_copy__62 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__62', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__62', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 42240, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__62(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 480
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 480*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 480*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dw/cdw7d4r35tw7apvkza6nggvk4jvyijtrij7yi2xadmgpfvcmp7gu.py
# Topologically Sorted Source Nodes: [input_85, input_86], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_85 => add_179, mul_228, mul_234, sub_30, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141
#   input_86 => add_180, clamp_max_12, clamp_min_12, div_12, mul_235
# Graph fragment:
#   %convolution_30 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=convolution_30]
#   %getitem_61 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=getitem_61]
#   %rsqrt_30 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=rsqrt_30]
#   %primals_198 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=primals_198]
#   %primals_199 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=primals_199]
#   %add_179 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_179]
#   %sub_30 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %getitem_61), kwargs = {})
#   %mul_228 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_30, %rsqrt_30), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_198, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_234 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_228, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_199, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %add_179 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_234, %unsqueeze_141), kwargs = {})
#   %add_180 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_179, 3), kwargs = {})
#   %clamp_min_12 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_180, 0), kwargs = {})
#   %clamp_max_12 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_12, 6), kwargs = {})
#   %mul_235 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_179, %clamp_max_12), kwargs = {})
#   %div_12 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_235, 6), kwargs = {})
#   return %add_179,%div_12
triton_poi_fused__native_batch_norm_legit_functional_hardswish_63 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_63', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_63', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2265600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_63(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 480)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mg/cmgqbhomc247al4ghbfafwxorhjgjrmlykm7ikui5wrfhkhcfk6i.py
# Topologically Sorted Source Nodes: [input_88], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_88 => add_185, mul_236, mul_242, sub_31, unsqueeze_142, unsqueeze_143, unsqueeze_144, unsqueeze_145
# Graph fragment:
#   %convolution_31 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=convolution_31]
#   %getitem_63 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=getitem_63]
#   %rsqrt_31 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=rsqrt_31]
#   %primals_204 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=primals_204]
#   %primals_205 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=primals_205]
#   %sub_31 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_31, %getitem_63), kwargs = {})
#   %mul_236 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %rsqrt_31), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_204, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %mul_242 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_236, %unsqueeze_143), kwargs = {})
#   %unsqueeze_144 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_205, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %add_185 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_242, %unsqueeze_145), kwargs = {})
#   return %add_185
triton_poi_fused__native_batch_norm_legit_functional_64 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_64', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_64', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2265600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_64(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 480)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zk/czkxr5zu4ol43mmoeej6gzqiiwy3dpvn57en5q7xwgol2mujfiyn.py
# Topologically Sorted Source Nodes: [input_89, scale_15], Original ATen: [aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_89 => add_186, clamp_max_13, clamp_min_13, div_13, mul_243
#   scale_15 => mean_3
# Graph fragment:
#   %add_185 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_185]
#   %add_186 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_185, 3), kwargs = {})
#   %clamp_min_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_186, 0), kwargs = {})
#   %clamp_max_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_13, 6), kwargs = {})
#   %mul_243 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_185, %clamp_max_13), kwargs = {})
#   %div_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_243, 6), kwargs = {})
#   %mean_3 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   return %buf336
triton_red_fused_hardswish_mean_65 = async_compile.triton('triton_red_fused_hardswish_mean_65', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_hardswish_mean_65', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 768000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_hardswish_mean_65(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 480)
    x1 = xindex // 480
    _tmp11 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_2 + 47040*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 3.0, tl.float32)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.full([1, 1], 0.0, tl.float32)
        tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
        tmp5 = tl.full([1, 1], 6.0, tl.float32)
        tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
        tmp7 = tmp0 * tmp6
        tmp8 = tl.full([1, 1], 0.16666666666666666, tl.float32)
        tmp9 = tmp7 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(r0_mask & xmask, tmp12, _tmp11)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mk/cmkdijkrades36irikpocefyp6afjncmjzmqktkww774vpwd6ces.py
# Topologically Sorted Source Nodes: [input_89, scale_15], Original ATen: [aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_89 => add_186, clamp_max_13, clamp_min_13, div_13, mul_243
#   scale_15 => mean_3
# Graph fragment:
#   %buf336 : Tensor "f32[2, 480, 1, 1, 2][960, 1, 1920, 1920, 480]cuda:0" = PlaceHolder[target=buf336]
#   %buf337 : Tensor "f32[2, 480, 1, 1][480, 1, 960, 960]cuda:0" = PlaceHolder[target=buf337]
#   %add_186 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_185, 3), kwargs = {})
#   %clamp_min_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_186, 0), kwargs = {})
#   %clamp_max_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_13, 6), kwargs = {})
#   %mul_243 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_185, %clamp_max_13), kwargs = {})
#   %div_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_243, 6), kwargs = {})
#   %mean_3 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   return %buf337,%mean_3
triton_per_fused_hardswish_mean_66 = async_compile.triton('triton_per_fused_hardswish_mean_66', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_hardswish_mean_66', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 15360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_hardswish_mean_66(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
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
    x0 = (xindex % 480)
    x1 = xindex // 480
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_2 + 960*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dj/cdjxyonaxkswftzodqsq44efec6gibltwyeidnd2xtnbvnjg6cot.py
# Topologically Sorted Source Nodes: [input_89, scale_15, v_6, getitem_12, flatten_13, mul_9, y_12, y_13, scale_16, scale_17], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
# Source node to ATen node mapping:
#   flatten_13 => view_13
#   getitem_12 => unsqueeze_146
#   input_89 => add_186, clamp_max_13, clamp_min_13, div_13, mul_243
#   mul_9 => mul_244
#   scale_15 => mean_3
#   scale_16 => unsqueeze_147, unsqueeze_148
#   scale_17 => relu_14
#   v_6 => view_12
#   y_12 => sum_7
#   y_13 => add_187
# Graph fragment:
#   %mean_3 : Tensor "f32[2, 480, 1, 1][480, 1, 960, 960]cuda:0" = PlaceHolder[target=mean_3]
#   %primals_206 : Tensor "f32[120, 480, 1, 1][480, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_206]
#   %sum_7 : Tensor "f32[2, 120][120, 1]cuda:0" = PlaceHolder[target=sum_7]
#   %primals_207 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=primals_207]
#   %add_186 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_185, 3), kwargs = {})
#   %clamp_min_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_186, 0), kwargs = {})
#   %clamp_max_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_13, 6), kwargs = {})
#   %mul_243 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_185, %clamp_max_13), kwargs = {})
#   %div_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_243, 6), kwargs = {})
#   %mean_3 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   %view_12 : Tensor "f32[2, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_3, [2, 480]), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[2, 1, 480][480, 480, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_12, 1), kwargs = {})
#   %view_13 : Tensor "f32[120, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_206, [120, 480]), kwargs = {})
#   %mul_244 : Tensor "f32[2, 120, 480][57600, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_146, %view_13), kwargs = {})
#   %sum_7 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_244, [-1]), kwargs = {})
#   %add_187 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_7, %primals_207), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[2, 120, 1][120, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_187, 2), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_147, 3), kwargs = {})
#   %relu_14 : Tensor "f32[2, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_148,), kwargs = {})
#   return %sum_7,%relu_14
triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_67 = async_compile.triton('triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_67', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_67', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2400, 'r0_': 234240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_67(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 480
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
    r0_2 = r0_index
    x1 = xindex // 120
    x0 = (xindex % 120)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 480*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 480*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pu/cpudrtw3ltp3n4cvmq6v4rwb3v7m54ge2arbhalcqzmauwvncizz.py
# Topologically Sorted Source Nodes: [v_7, getitem_14, flatten_15, mul_10, y_14, y_15], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_15 => view_15
#   getitem_14 => unsqueeze_149
#   mul_10 => mul_245
#   v_7 => view_14
#   y_14 => sum_8
#   y_15 => add_188
# Graph fragment:
#   %relu_14 : Tensor "f32[2, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=relu_14]
#   %primals_208 : Tensor "f32[480, 120, 1, 1][120, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_208]
#   %sum_8 : Tensor "f32[2, 480][480, 1]cuda:0" = PlaceHolder[target=sum_8]
#   %primals_209 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=primals_209]
#   %view_14 : Tensor "f32[2, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_14, [2, 120]), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[2, 1, 120][120, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_14, 1), kwargs = {})
#   %view_15 : Tensor "f32[480, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_208, [480, 120]), kwargs = {})
#   %mul_245 : Tensor "f32[2, 480, 120][57600, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_149, %view_15), kwargs = {})
#   %sum_8 : Tensor "f32[2, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_245, [-1]), kwargs = {})
#   %add_188 : Tensor "f32[2, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_8, %primals_209), kwargs = {})
#   return %sum_8,%add_188
triton_per_fused_add_mul_sum_unsqueeze_view_68 = async_compile.triton('triton_per_fused_add_mul_sum_unsqueeze_view_68', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_sum_unsqueeze_view_68', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 9600, 'r0_': 231360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_sum_unsqueeze_view_68(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 120
    R0_BLOCK: tl.constexpr = 128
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
    x1 = xindex // 480
    x0 = (xindex % 480)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 120*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 120*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uw/cuwvzsawzkqxqy3zgs4r2zjgbnahubuwcdxucnsv52ply2zl3jjo.py
# Topologically Sorted Source Nodes: [input_89, y_15, scale_18, scale_19, input_90], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_89 => add_186, clamp_max_13, clamp_min_13, div_13, mul_243
#   input_90 => mul_246
#   scale_18 => unsqueeze_150, unsqueeze_151
#   scale_19 => add_189, clamp_max_14, clamp_min_14, div_14
#   y_15 => add_188
# Graph fragment:
#   %add_188 : Tensor "f32[2, 480][480, 1]cuda:0" = PlaceHolder[target=add_188]
#   %add_185 : Tensor "f32[2, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_185]
#   %add_186 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_185, 3), kwargs = {})
#   %clamp_min_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_186, 0), kwargs = {})
#   %clamp_max_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_13, 6), kwargs = {})
#   %mul_243 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_185, %clamp_max_13), kwargs = {})
#   %div_13 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_243, 6), kwargs = {})
#   %add_188 : Tensor "f32[2, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_8, %primals_209), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[2, 480, 1][480, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_188, 2), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, 3), kwargs = {})
#   %add_189 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_151, 3), kwargs = {})
#   %clamp_min_14 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_189, 0), kwargs = {})
#   %clamp_max_14 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_14, 6), kwargs = {})
#   %div_14 : Tensor "f32[2, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_14, 6), kwargs = {})
#   %mul_246 : Tensor "f32[2, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_14, %div_13), kwargs = {})
#   return %mul_246
triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_69 = async_compile.triton('triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_69', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_69', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2261760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_69(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 480)
    x2 = xindex // 94080
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 480*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 + tmp1
    tmp11 = tl.maximum(tmp10, tmp3, tl.PropagateNan.ALL)
    tmp12 = tl.minimum(tmp11, tmp5, tl.PropagateNan.ALL)
    tmp13 = tmp9 * tmp12
    tmp14 = tmp13 * tmp7
    tmp15 = tmp8 * tmp14
    tl.store(in_out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bg/cbgjgfvdbvpft5nnvv4p7ca7z6xvzjz5cvfcklwo2fmxlojymk7a.py
# Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_92 => var_mean_32
# Graph fragment:
#   %convolution_32 : Tensor "f32[2, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=convolution_32]
#   %var_mean_32 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_32, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf345,%buf346,%buf347
triton_red_fused__native_batch_norm_legit_functional_70 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_70', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 512, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_70', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 186368, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_70(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 448
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 112)
    x1 = xindex // 112
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 112*r0_2 + 10976*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lg/clgpzvj67oxlbmhxszjog7blnf4inwykpeiittenc3bydf5vpfmz.py
# Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_92 => add_191, add_192, add_193, mul_248, mul_249, mul_250, mul_251, mul_252, rsqrt_32, squeeze_96, squeeze_98, var_mean_32
# Graph fragment:
#   %buf345 : Tensor "f32[1, 112, 1, 1, 4][448, 1, 448, 448, 112]cuda:0" = PlaceHolder[target=buf345]
#   %buf346 : Tensor "f32[1, 112, 1, 1, 4][448, 1, 448, 448, 112]cuda:0" = PlaceHolder[target=buf346]
#   %buf347 : Tensor "f32[1, 112, 1, 1, 4][448, 1, 448, 448, 112]cuda:0" = PlaceHolder[target=buf347]
#   %buf349 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=buf349]
#   %getitem_65 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=getitem_65]
#   %copy__97 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=copy__97]
#   %add_192 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=add_192]
#   %copy__98 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=copy__98]
#   %add_193 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=add_193]
#   %var_mean_32 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_32, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_191 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_64, 0.001), kwargs = {})
#   %rsqrt_32 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_191,), kwargs = {})
#   %squeeze_96 : Tensor "f32[112][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_65, [0, 2, 3]), kwargs = {})
#   %mul_248 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_96, 0.01), kwargs = {})
#   %mul_249 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_212, 0.99), kwargs = {})
#   %add_192 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_248, %mul_249), kwargs = {})
#   %squeeze_98 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_64, [0, 2, 3]), kwargs = {})
#   %mul_250 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_98, 1.0025575447570332), kwargs = {})
#   %mul_251 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_250, 0.01), kwargs = {})
#   %mul_252 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_213, 0.99), kwargs = {})
#   %add_193 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_251, %mul_252), kwargs = {})
#   %copy__97 : Tensor "f32[112][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_212, %add_192), kwargs = {})
#   %copy__98 : Tensor "f32[112][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_213, %add_193), kwargs = {})
#   return %getitem_65,%buf349,%rsqrt_32,%add_192,%buf744,%add_193,%buf747
triton_per_fused__native_batch_norm_legit_functional_copy__71 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__71', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__71', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 10752, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__71(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr1, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 112
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 112*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 112*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 112*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/le/clejitpkqlzupdo34iontebhmu47qbt36mzdefbvfcbxkxsjh33o.py
# Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_92 => add_191, add_194, mul_247, mul_253, rsqrt_32, sub_32, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, var_mean_32
# Graph fragment:
#   %convolution_32 : Tensor "f32[2, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=convolution_32]
#   %getitem_65 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=getitem_65]
#   %buf349 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=buf349]
#   %primals_214 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=primals_214]
#   %primals_215 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=primals_215]
#   %var_mean_32 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_32, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_191 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_64, 0.001), kwargs = {})
#   %rsqrt_32 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_191,), kwargs = {})
#   %sub_32 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_32, %getitem_65), kwargs = {})
#   %mul_247 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_32, %rsqrt_32), kwargs = {})
#   %unsqueeze_152 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_214, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %mul_253 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_247, %unsqueeze_153), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_215, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %add_194 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_253, %unsqueeze_155), kwargs = {})
#   return %add_194
triton_poi_fused__native_batch_norm_legit_functional_72 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_72', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_72', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 528640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_72(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43904
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 112)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 392.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bj/cbjug2aejf2ie6vjqgrvqmtmnj4hswhy3qbjmemqwfwpfon7uyh3.py
# Topologically Sorted Source Nodes: [input_94], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_94 => var_mean_33
# Graph fragment:
#   %convolution_33 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=convolution_33]
#   %var_mean_33 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_33, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf354,%buf355,%buf356
triton_red_fused__native_batch_norm_legit_functional_73 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_73', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_73', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 1118208, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_73(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2688
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 672)
    x1 = xindex // 672
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 65856*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
    tl.store(out_ptr1 + (x3), tmp6, xmask)
    tl.store(out_ptr2 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yk/cykxjb2burhqgtaxtosslqlgrhuyii4z5hujjqmhsw2yt4wjjzxu.py
# Topologically Sorted Source Nodes: [input_94], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_94 => add_196, add_197, add_198, mul_255, mul_256, mul_257, mul_258, mul_259, rsqrt_33, squeeze_101, squeeze_99, var_mean_33
# Graph fragment:
#   %buf354 : Tensor "f32[1, 672, 1, 1, 4][2688, 1, 2688, 2688, 672]cuda:0" = PlaceHolder[target=buf354]
#   %buf355 : Tensor "f32[1, 672, 1, 1, 4][2688, 1, 2688, 2688, 672]cuda:0" = PlaceHolder[target=buf355]
#   %buf356 : Tensor "f32[1, 672, 1, 1, 4][2688, 1, 2688, 2688, 672]cuda:0" = PlaceHolder[target=buf356]
#   %buf358 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf358]
#   %getitem_67 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=getitem_67]
#   %copy__100 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=copy__100]
#   %add_197 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=add_197]
#   %copy__101 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=copy__101]
#   %add_198 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=add_198]
#   %var_mean_33 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_33, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_196 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_66, 0.001), kwargs = {})
#   %rsqrt_33 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_196,), kwargs = {})
#   %squeeze_99 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_67, [0, 2, 3]), kwargs = {})
#   %mul_255 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_99, 0.01), kwargs = {})
#   %mul_256 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_218, 0.99), kwargs = {})
#   %add_197 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_255, %mul_256), kwargs = {})
#   %squeeze_101 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_66, [0, 2, 3]), kwargs = {})
#   %mul_257 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_101, 1.0025575447570332), kwargs = {})
#   %mul_258 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_257, 0.01), kwargs = {})
#   %mul_259 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_219, 0.99), kwargs = {})
#   %add_198 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_258, %mul_259), kwargs = {})
#   %copy__100 : Tensor "f32[672][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_218, %add_197), kwargs = {})
#   %copy__101 : Tensor "f32[672][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_219, %add_198), kwargs = {})
#   return %getitem_67,%buf358,%rsqrt_33,%add_197,%buf752,%add_198,%buf755
triton_per_fused__native_batch_norm_legit_functional_copy__74 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_copy__74', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_copy__74', 'mutated_arg_names': ['in_ptr3', 'in_ptr4', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 59136, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_copy__74(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 672
    r0_numel = 4
    R0_BLOCK: tl.constexpr = 4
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
    tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 672*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 672*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr3 + (x0), xmask)
    tmp30 = tl.load(in_ptr4 + (x0), xmask)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tmp16 = tl.full([1, 1], 392.0, tl.float32)
    tmp17 = (tmp14 / tmp16)
    tmp18 = tl.full([1, 1], 0.001, tl.float32)
    tmp19 = tmp17 + tmp18
    tmp20 = libdevice.rsqrt(tmp19)
    tmp21 = tl.full([1, 1], 0.01, tl.float32)
    tmp22 = tmp13 * tmp21
    tmp24 = tl.full([1, 1], 0.99, tl.float32)
    tmp25 = tmp23 * tmp24
    tmp26 = tmp22 + tmp25
    tmp27 = tl.full([1, 1], 1.0025575447570332, tl.float32)
    tmp28 = tmp17 * tmp27
    tmp29 = tmp28 * tmp21
    tmp31 = tmp30 * tmp24
    tmp32 = tmp29 + tmp31
    tl.store(out_ptr2 + (x0), tmp20, xmask)
    tl.store(out_ptr4 + (x0), tmp26, xmask)
    tl.store(out_ptr6 + (x0), tmp32, xmask)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sa/csajuup2keh2lued6kwjrw6s34loj6zuvgqdz4v5pjfgfuhms3qm.py
# Topologically Sorted Source Nodes: [input_94, input_95], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
# Source node to ATen node mapping:
#   input_94 => add_199, mul_254, mul_260, sub_33, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   input_95 => add_200, clamp_max_15, clamp_min_15, div_15, mul_261
# Graph fragment:
#   %convolution_33 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=convolution_33]
#   %getitem_67 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=getitem_67]
#   %rsqrt_33 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=rsqrt_33]
#   %primals_220 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_220]
#   %primals_221 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_221]
#   %add_199 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_199]
#   %sub_33 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %getitem_67), kwargs = {})
#   %mul_254 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_33, %rsqrt_33), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_220, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_260 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_254, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_221, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_199 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_260, %unsqueeze_159), kwargs = {})
#   %add_200 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_199, 3), kwargs = {})
#   %clamp_min_15 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_200, 0), kwargs = {})
#   %clamp_max_15 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_15, 6), kwargs = {})
#   %mul_261 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_199, %clamp_max_15), kwargs = {})
#   %div_15 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_261, 6), kwargs = {})
#   return %add_199,%div_15
triton_poi_fused__native_batch_norm_legit_functional_hardswish_75 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_hardswish_75', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_hardswish_75', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3171840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_hardswish_75(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 263424
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 672)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6j/c6j6wfmiz3txjfhb6ti4ifxvbsiwgdtgkkjbksf3te4547vnwaz4.py
# Topologically Sorted Source Nodes: [input_97], Original ATen: [aten._native_batch_norm_legit_functional]
# Source node to ATen node mapping:
#   input_97 => add_205, mul_262, mul_268, sub_34, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163
# Graph fragment:
#   %convolution_34 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=convolution_34]
#   %getitem_69 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=getitem_69]
#   %rsqrt_34 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=rsqrt_34]
#   %primals_226 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_226]
#   %primals_227 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_227]
#   %sub_34 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %getitem_69), kwargs = {})
#   %mul_262 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %rsqrt_34), kwargs = {})
#   %unsqueeze_160 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_226, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %mul_268 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_262, %unsqueeze_161), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_227, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %add_205 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_268, %unsqueeze_163), kwargs = {})
#   return %add_205
triton_poi_fused__native_batch_norm_legit_functional_76 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_76', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_76', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3171840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_76(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 263424
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 672)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tl.store(out_ptr0 + (x2), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7k/c7k33cgkge4mi24elmwk2hs7ug6dt6cl3rnyzjn5ncncu27rc4pc.py
# Topologically Sorted Source Nodes: [input_98, scale_20], Original ATen: [aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_98 => add_206, clamp_max_16, clamp_min_16, div_16, mul_269
#   scale_20 => mean_4
# Graph fragment:
#   %add_205 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_205]
#   %add_206 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_205, 3), kwargs = {})
#   %clamp_min_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_206, 0), kwargs = {})
#   %clamp_max_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_16, 6), kwargs = {})
#   %mul_269 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_205, %clamp_max_16), kwargs = {})
#   %div_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_269, 6), kwargs = {})
#   %mean_4 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   return %buf372
triton_red_fused_hardswish_mean_77 = async_compile.triton('triton_red_fused_hardswish_mean_77', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_hardswish_mean_77', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1075200, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_hardswish_mean_77(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2688
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 672)
    x1 = xindex // 672
    _tmp11 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 65856*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 3.0, tl.float32)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.full([1, 1], 0.0, tl.float32)
        tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
        tmp5 = tl.full([1, 1], 6.0, tl.float32)
        tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
        tmp7 = tmp0 * tmp6
        tmp8 = tl.full([1, 1], 0.16666666666666666, tl.float32)
        tmp9 = tmp7 * tmp8
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(r0_mask & xmask, tmp12, _tmp11)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jn/cjngfhfijvwrf477756f5m4q7dtcbeyxo3fjdtvqxuw2yvi5vlrx.py
# Topologically Sorted Source Nodes: [input_98, scale_20], Original ATen: [aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_98 => add_206, clamp_max_16, clamp_min_16, div_16, mul_269
#   scale_20 => mean_4
# Graph fragment:
#   %buf372 : Tensor "f32[2, 672, 1, 1, 2][1344, 1, 2688, 2688, 672]cuda:0" = PlaceHolder[target=buf372]
#   %buf373 : Tensor "f32[2, 672, 1, 1][672, 1, 1344, 1344]cuda:0" = PlaceHolder[target=buf373]
#   %add_206 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_205, 3), kwargs = {})
#   %clamp_min_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_206, 0), kwargs = {})
#   %clamp_max_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_16, 6), kwargs = {})
#   %mul_269 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_205, %clamp_max_16), kwargs = {})
#   %div_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_269, 6), kwargs = {})
#   %mean_4 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   return %buf373,%mean_4
triton_per_fused_hardswish_mean_78 = async_compile.triton('triton_per_fused_hardswish_mean_78', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_hardswish_mean_78', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 21504, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_hardswish_mean_78(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1344
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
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
    x0 = (xindex % 672)
    x1 = xindex // 672
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 1344*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5a/c5aevitusc22rvj3hhq5humia4ng6svx2qsc6qwkbchqzck7fbua.py
# Topologically Sorted Source Nodes: [input_98, scale_20, v_8, getitem_16, flatten_17, mul_12, y_16, y_17, scale_21, scale_22], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
# Source node to ATen node mapping:
#   flatten_17 => view_17
#   getitem_16 => unsqueeze_164
#   input_98 => add_206, clamp_max_16, clamp_min_16, div_16, mul_269
#   mul_12 => mul_270
#   scale_20 => mean_4
#   scale_21 => unsqueeze_165, unsqueeze_166
#   scale_22 => relu_15
#   v_8 => view_16
#   y_16 => sum_9
#   y_17 => add_207
# Graph fragment:
#   %mean_4 : Tensor "f32[2, 672, 1, 1][672, 1, 1344, 1344]cuda:0" = PlaceHolder[target=mean_4]
#   %primals_228 : Tensor "f32[168, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_228]
#   %sum_9 : Tensor "f32[2, 168][168, 1]cuda:0" = PlaceHolder[target=sum_9]
#   %primals_229 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=primals_229]
#   %add_206 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_205, 3), kwargs = {})
#   %clamp_min_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_206, 0), kwargs = {})
#   %clamp_max_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_16, 6), kwargs = {})
#   %mul_269 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_205, %clamp_max_16), kwargs = {})
#   %div_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_269, 6), kwargs = {})
#   %mean_4 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   %view_16 : Tensor "f32[2, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_4, [2, 672]), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[2, 1, 672][672, 672, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_16, 1), kwargs = {})
#   %view_17 : Tensor "f32[168, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_228, [168, 672]), kwargs = {})
#   %mul_270 : Tensor "f32[2, 168, 672][112896, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_164, %view_17), kwargs = {})
#   %sum_9 : Tensor "f32[2, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_270, [-1]), kwargs = {})
#   %add_207 : Tensor "f32[2, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_9, %primals_229), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[2, 168, 1][168, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_207, 2), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[2, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_165, 3), kwargs = {})
#   %relu_15 : Tensor "f32[2, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_166,), kwargs = {})
#   return %sum_9,%relu_15
triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79 = async_compile.triton('triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3360, 'r0_': 456960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 336
    r0_numel = 672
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
    x1 = xindex // 168
    x0 = (xindex % 168)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 672*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 672*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rz/crzrznhelu6d7ipptlhclaqqd627rauxu6gya2vi5loqc6ltuia7.py
# Topologically Sorted Source Nodes: [v_9, getitem_18, flatten_19, mul_13, y_18, y_19], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_19 => view_19
#   getitem_18 => unsqueeze_167
#   mul_13 => mul_271
#   v_9 => view_18
#   y_18 => sum_10
#   y_19 => add_208
# Graph fragment:
#   %relu_15 : Tensor "f32[2, 168, 1, 1][168, 1, 168, 168]cuda:0" = PlaceHolder[target=relu_15]
#   %primals_230 : Tensor "f32[672, 168, 1, 1][168, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_230]
#   %sum_10 : Tensor "f32[2, 672][672, 1]cuda:0" = PlaceHolder[target=sum_10]
#   %primals_231 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_231]
#   %view_18 : Tensor "f32[2, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_15, [2, 168]), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[2, 1, 168][168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_18, 1), kwargs = {})
#   %view_19 : Tensor "f32[672, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_230, [672, 168]), kwargs = {})
#   %mul_271 : Tensor "f32[2, 672, 168][112896, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_167, %view_19), kwargs = {})
#   %sum_10 : Tensor "f32[2, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_271, [-1]), kwargs = {})
#   %add_208 : Tensor "f32[2, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_10, %primals_231), kwargs = {})
#   return %sum_10,%add_208
triton_per_fused_add_mul_sum_unsqueeze_view_80 = async_compile.triton('triton_per_fused_add_mul_sum_unsqueeze_view_80', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_sum_unsqueeze_view_80', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 13440, 'r0_': 452928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_sum_unsqueeze_view_80(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1344
    r0_numel = 168
    R0_BLOCK: tl.constexpr = 256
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
    x1 = xindex // 672
    x0 = (xindex % 672)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 168*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 168*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xg/cxgaapvr2ko2cz2gf2wh6c6cmtx425i7q77hk5ue4lsx4iie46vb.py
# Topologically Sorted Source Nodes: [input_98, y_19, scale_23, scale_24, input_99], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_98 => add_206, clamp_max_16, clamp_min_16, div_16, mul_269
#   input_99 => mul_272
#   scale_23 => unsqueeze_168, unsqueeze_169
#   scale_24 => add_209, clamp_max_17, clamp_min_17, div_17
#   y_19 => add_208
# Graph fragment:
#   %add_208 : Tensor "f32[2, 672][672, 1]cuda:0" = PlaceHolder[target=add_208]
#   %add_205 : Tensor "f32[2, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_205]
#   %add_206 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_205, 3), kwargs = {})
#   %clamp_min_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_206, 0), kwargs = {})
#   %clamp_max_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_16, 6), kwargs = {})
#   %mul_269 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_205, %clamp_max_16), kwargs = {})
#   %div_16 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_269, 6), kwargs = {})
#   %add_208 : Tensor "f32[2, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_10, %primals_231), kwargs = {})
#   %unsqueeze_168 : Tensor "f32[2, 672, 1][672, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_208, 2), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, 3), kwargs = {})
#   %add_209 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_169, 3), kwargs = {})
#   %clamp_min_17 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_209, 0), kwargs = {})
#   %clamp_max_17 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_17, 6), kwargs = {})
#   %div_17 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_17, 6), kwargs = {})
#   %mul_272 : Tensor "f32[2, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_17, %div_16), kwargs = {})
#   return %mul_272
triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_81 = async_compile.triton('triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_81', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_81', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3166464}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_81(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 263424
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex // 131712
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 + tmp1
    tmp11 = tl.maximum(tmp10, tmp3, tl.PropagateNan.ALL)
    tmp12 = tl.minimum(tmp11, tmp5, tl.PropagateNan.ALL)
    tmp13 = tmp9 * tmp12
    tmp14 = tmp13 * tmp7
    tmp15 = tmp8 * tmp14
    tl.store(in_out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l6/cl6db4csojixacgs7p4xdd6cbp4upz5w6inncg4xekcvrzapvvpw.py
# Topologically Sorted Source Nodes: [input_101, result_7], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
# Source node to ATen node mapping:
#   input_101 => add_211, add_214, mul_273, mul_279, rsqrt_35, sub_35, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, var_mean_35
#   result_7 => add_215
# Graph fragment:
#   %convolution_35 : Tensor "f32[2, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=convolution_35]
#   %getitem_71 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=getitem_71]
#   %buf385 : Tensor "f32[1, 112, 1, 1][112, 1, 112, 112]cuda:0" = PlaceHolder[target=buf385]
#   %primals_236 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=primals_236]
#   %primals_237 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=primals_237]
#   %add_194 : Tensor "f32[2, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=add_194]
#   %var_mean_35 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_35, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_211 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_70, 0.001), kwargs = {})
#   %rsqrt_35 : Tensor "f32[1, 112, 1, 1][112, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_211,), kwargs = {})
#   %sub_35 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %getitem_71), kwargs = {})
#   %mul_273 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %rsqrt_35), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_236, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_279 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_273, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_237, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %add_214 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_279, %unsqueeze_173), kwargs = {})
#   %add_215 : Tensor "f32[2, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_214, %add_194), kwargs = {})
#   return %add_215
triton_poi_fused__native_batch_norm_legit_functional_add_82 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_functional_add_82', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_functional_add_82', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 704256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_functional_add_82(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43904
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 112)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 392.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 0.001, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/75/c75hprnj76afmblcrn5tizmxa2v2ookxm7pjwawvreiiiork5vgg.py
# Topologically Sorted Source Nodes: [input_106], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_106 => add_223, add_224, add_225, mul_289, mul_290, mul_291, mul_292, mul_293, rsqrt_37, squeeze_111, squeeze_113, var_mean_37
# Graph fragment:
#   %convolution_37 : Tensor "f32[2, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=convolution_37]
#   %buf401 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf401]
#   %getitem_75 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=getitem_75]
#   %copy__112 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=copy__112]
#   %add_224 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=add_224]
#   %copy__113 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=copy__113]
#   %add_225 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=add_225]
#   %var_mean_37 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_37, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_223 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_74, 0.001), kwargs = {})
#   %rsqrt_37 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_223,), kwargs = {})
#   %squeeze_111 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_75, [0, 2, 3]), kwargs = {})
#   %mul_289 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_111, 0.01), kwargs = {})
#   %mul_290 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_246, 0.99), kwargs = {})
#   %add_224 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_289, %mul_290), kwargs = {})
#   %squeeze_113 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_74, [0, 2, 3]), kwargs = {})
#   %mul_291 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_113, 1.0103092783505154), kwargs = {})
#   %mul_292 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_291, 0.01), kwargs = {})
#   %mul_293 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_247, 0.99), kwargs = {})
#   %add_225 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_292, %mul_293), kwargs = {})
#   %copy__112 : Tensor "f32[672][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_246, %add_224), kwargs = {})
#   %copy__113 : Tensor "f32[672][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_247, %add_225), kwargs = {})
#   return %getitem_75,%buf401,%rsqrt_37,%add_224,%buf784,%add_225,%buf787
triton_red_fused__native_batch_norm_legit_functional_copy__83 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_copy__83', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__83', 'mutated_arg_names': ['in_ptr1', 'in_ptr2', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 290304, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_copy__83(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 672
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tmp15 = tl.load(in_ptr1 + (x0), xmask)
    tmp22 = tl.load(in_ptr2 + (x0), xmask)
    tmp8 = tl.full([1, 1], 98.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1, 1], 0.001, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tl.full([1, 1], 0.01, tl.float32)
    tmp14 = tmp2 * tmp13
    tmp16 = tl.full([1, 1], 0.99, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.full([1, 1], 1.0103092783505154, tl.float32)
    tmp20 = tmp9 * tmp19
    tmp21 = tmp20 * tmp13
    tmp23 = tmp22 * tmp16
    tmp24 = tmp21 + tmp23
    tl.store(out_ptr2 + (x0), tmp12, xmask)
    tl.store(out_ptr4 + (x0), tmp18, xmask)
    tl.store(out_ptr6 + (x0), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ov/covzlcxvfbspa3xbxwnrbksdt44kdrwmit6g3vsver6qjwuhzpl5.py
# Topologically Sorted Source Nodes: [input_106, input_107, scale_25], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_106 => add_226, mul_288, mul_294, sub_37, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181
#   input_107 => add_227, clamp_max_19, clamp_min_19, div_19, mul_295
#   scale_25 => mean_5
# Graph fragment:
#   %convolution_37 : Tensor "f32[2, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=convolution_37]
#   %getitem_75 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=getitem_75]
#   %rsqrt_37 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=rsqrt_37]
#   %primals_248 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_248]
#   %primals_249 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=primals_249]
#   %add_226 : Tensor "f32[2, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=add_226]
#   %buf405 : Tensor "f32[2, 672, 1, 1][672, 1, 1344, 1344]cuda:0" = PlaceHolder[target=buf405]
#   %sub_37 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %getitem_75), kwargs = {})
#   %mul_288 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %rsqrt_37), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_248, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_294 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_288, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_249, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %add_226 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_294, %unsqueeze_181), kwargs = {})
#   %add_227 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_226, 3), kwargs = {})
#   %clamp_min_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_227, 0), kwargs = {})
#   %clamp_max_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_19, 6), kwargs = {})
#   %mul_295 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_226, %clamp_max_19), kwargs = {})
#   %div_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_295, 6), kwargs = {})
#   %mean_5 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_19, [-1, -2], True), kwargs = {})
#   return %add_226,%buf405,%mean_5
triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_84 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_84', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_84', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 811776, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_84(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1344
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    x0 = (xindex % 672)
    x1 = xindex // 672
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 32928*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1, 1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1, 1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tl.full([1, 1], 49.0, tl.float32)
    tmp23 = (tmp21 / tmp22)
    tl.store(out_ptr0 + (x0 + 672*r0_2 + 32928*x1), tmp8, r0_mask & xmask)
    tl.store(in_out_ptr0 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3v/c3v2cq36colpvna63kpbggzcbo2libzxss5jybyambcqb7rybme4.py
# Topologically Sorted Source Nodes: [input_107, y_23, scale_28, scale_29, input_108], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_107 => add_227, clamp_max_19, clamp_min_19, div_19, mul_295
#   input_108 => mul_298
#   scale_28 => unsqueeze_186, unsqueeze_187
#   scale_29 => add_230, clamp_max_20, clamp_min_20, div_20
#   y_23 => add_229
# Graph fragment:
#   %add_229 : Tensor "f32[2, 672][672, 1]cuda:0" = PlaceHolder[target=add_229]
#   %add_226 : Tensor "f32[2, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=add_226]
#   %add_227 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_226, 3), kwargs = {})
#   %clamp_min_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_227, 0), kwargs = {})
#   %clamp_max_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_19, 6), kwargs = {})
#   %mul_295 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_226, %clamp_max_19), kwargs = {})
#   %div_19 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_295, 6), kwargs = {})
#   %add_229 : Tensor "f32[2, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_12, %primals_253), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[2, 672, 1][672, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_229, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_230 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_187, 3), kwargs = {})
#   %clamp_min_20 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_230, 0), kwargs = {})
#   %clamp_max_20 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_20, 6), kwargs = {})
#   %div_20 : Tensor "f32[2, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_20, 6), kwargs = {})
#   %mul_298 : Tensor "f32[2, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_20, %div_19), kwargs = {})
#   return %mul_298
triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_85 = async_compile.triton('triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_85', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_85', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 795648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_85(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65856
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex // 32928
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 + tmp1
    tmp11 = tl.maximum(tmp10, tmp3, tl.PropagateNan.ALL)
    tmp12 = tl.minimum(tmp11, tmp5, tl.PropagateNan.ALL)
    tmp13 = tmp9 * tmp12
    tmp14 = tmp13 * tmp7
    tmp15 = tmp8 * tmp14
    tl.store(in_out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oj/cojzbnooappn7csdflknudzh2qzlybp5fp4gaziuosnqe2ifnqok.py
# Topologically Sorted Source Nodes: [input_110], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_110 => add_232, add_233, add_234, add_235, mul_299, mul_300, mul_301, mul_302, mul_303, mul_304, mul_305, rsqrt_38, squeeze_114, squeeze_116, sub_38, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191, var_mean_38
# Graph fragment:
#   %convolution_38 : Tensor "f32[2, 160, 7, 7][7840, 1, 1120, 160]cuda:0" = PlaceHolder[target=convolution_38]
#   %buf414 : Tensor "f32[1, 160, 1, 1][160, 1, 160, 160]cuda:0" = PlaceHolder[target=buf414]
#   %getitem_77 : Tensor "f32[1, 160, 1, 1][160, 1, 160, 160]cuda:0" = PlaceHolder[target=getitem_77]
#   %copy__115 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=copy__115]
#   %add_233 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=add_233]
#   %copy__116 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=copy__116]
#   %add_234 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=add_234]
#   %primals_258 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=primals_258]
#   %primals_259 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=primals_259]
#   %var_mean_38 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_38, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_232 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_76, 0.001), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_232,), kwargs = {})
#   %sub_38 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_38, %getitem_77), kwargs = {})
#   %mul_299 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %rsqrt_38), kwargs = {})
#   %squeeze_114 : Tensor "f32[160][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_77, [0, 2, 3]), kwargs = {})
#   %mul_300 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_114, 0.01), kwargs = {})
#   %mul_301 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_256, 0.99), kwargs = {})
#   %add_233 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_300, %mul_301), kwargs = {})
#   %squeeze_116 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_76, [0, 2, 3]), kwargs = {})
#   %mul_302 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_116, 1.0103092783505154), kwargs = {})
#   %mul_303 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_302, 0.01), kwargs = {})
#   %mul_304 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_257, 0.99), kwargs = {})
#   %add_234 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_303, %mul_304), kwargs = {})
#   %unsqueeze_188 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_258, -1), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_188, -1), kwargs = {})
#   %mul_305 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_299, %unsqueeze_189), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_259, -1), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_190, -1), kwargs = {})
#   %add_235 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_305, %unsqueeze_191), kwargs = {})
#   %copy__115 : Tensor "f32[160][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_256, %add_233), kwargs = {})
#   %copy__116 : Tensor "f32[160][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_257, %add_234), kwargs = {})
#   return %getitem_77,%buf414,%rsqrt_38,%add_233,%buf792,%add_234,%buf795,%add_235
triton_red_fused__native_batch_norm_legit_functional_copy__86 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_copy__86', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__86', 'mutated_arg_names': ['in_ptr1', 'in_ptr2', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 195840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_copy__86(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 160
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 160*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tmp15 = tl.load(in_ptr1 + (x0), xmask)
    tmp22 = tl.load(in_ptr2 + (x0), xmask)
    tmp8 = tl.full([1, 1], 98.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1, 1], 0.001, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tl.full([1, 1], 0.01, tl.float32)
    tmp14 = tmp2 * tmp13
    tmp16 = tl.full([1, 1], 0.99, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.full([1, 1], 1.0103092783505154, tl.float32)
    tmp20 = tmp9 * tmp19
    tmp21 = tmp20 * tmp13
    tmp23 = tmp22 * tmp16
    tmp24 = tmp21 + tmp23
    tl.store(out_ptr2 + (x0), tmp12, xmask)
    tl.store(out_ptr4 + (x0), tmp18, xmask)
    tl.store(out_ptr6 + (x0), tmp24, xmask)
    tmp28 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp25 = tl.load(in_ptr0 + (x0 + 160*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp26 = tmp25 - tmp2
        tmp27 = tmp26 * tmp12
        tmp29 = tmp27 * tmp28
        tmp31 = tmp29 + tmp30
        tl.store(out_ptr7 + (x0 + 160*r0_1), tmp31, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6c/c6czauqoae7cg5cqgw3mfb7daotah7f5ukflwbcwbrpisgoiaodp.py
# Topologically Sorted Source Nodes: [input_112, input_113], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.copy_]
# Source node to ATen node mapping:
#   input_112 => add_237, add_238, add_239, add_240, mul_306, mul_307, mul_308, mul_309, mul_310, mul_311, mul_312, rsqrt_39, squeeze_117, squeeze_119, sub_39, unsqueeze_192, unsqueeze_193, unsqueeze_194, unsqueeze_195, var_mean_39
#   input_113 => add_241, clamp_max_21, clamp_min_21, div_21, mul_313
# Graph fragment:
#   %convolution_39 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=convolution_39]
#   %buf420 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=buf420]
#   %getitem_79 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=getitem_79]
#   %copy__118 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=copy__118]
#   %add_238 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=add_238]
#   %copy__119 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=copy__119]
#   %add_239 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=add_239]
#   %rsqrt_39 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=rsqrt_39]
#   %primals_264 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_264]
#   %primals_265 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_265]
#   %add_240 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=add_240]
#   %var_mean_39 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_39, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_237 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_78, 0.001), kwargs = {})
#   %rsqrt_39 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_237,), kwargs = {})
#   %sub_39 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_39, %getitem_79), kwargs = {})
#   %mul_306 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %rsqrt_39), kwargs = {})
#   %squeeze_117 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_79, [0, 2, 3]), kwargs = {})
#   %mul_307 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_117, 0.01), kwargs = {})
#   %mul_308 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_262, 0.99), kwargs = {})
#   %add_238 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_307, %mul_308), kwargs = {})
#   %squeeze_119 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_78, [0, 2, 3]), kwargs = {})
#   %mul_309 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_119, 1.0103092783505154), kwargs = {})
#   %mul_310 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_309, 0.01), kwargs = {})
#   %mul_311 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_263, 0.99), kwargs = {})
#   %add_239 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_310, %mul_311), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_264, -1), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, -1), kwargs = {})
#   %mul_312 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_306, %unsqueeze_193), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_265, -1), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, -1), kwargs = {})
#   %add_240 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_312, %unsqueeze_195), kwargs = {})
#   %add_241 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_240, 3), kwargs = {})
#   %clamp_min_21 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_241, 0), kwargs = {})
#   %clamp_max_21 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_21, 6), kwargs = {})
#   %mul_313 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_240, %clamp_max_21), kwargs = {})
#   %div_21 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_313, 6), kwargs = {})
#   %copy__118 : Tensor "f32[960][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_262, %add_238), kwargs = {})
#   %copy__119 : Tensor "f32[960][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_263, %add_239), kwargs = {})
#   return %getitem_79,%buf420,%rsqrt_39,%add_238,%buf800,%add_239,%buf803,%add_240,%div_21
triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87', 'mutated_arg_names': ['in_out_ptr0', 'in_ptr1', 'in_ptr2', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1175040, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 960*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tmp15 = tl.load(in_ptr1 + (x0), xmask)
    tmp22 = tl.load(in_ptr2 + (x0), xmask)
    tmp8 = tl.full([1, 1], 98.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1, 1], 0.001, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tl.full([1, 1], 0.01, tl.float32)
    tmp14 = tmp2 * tmp13
    tmp16 = tl.full([1, 1], 0.99, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.full([1, 1], 1.0103092783505154, tl.float32)
    tmp20 = tmp9 * tmp19
    tmp21 = tmp20 * tmp13
    tmp23 = tmp22 * tmp16
    tmp24 = tmp21 + tmp23
    tl.store(out_ptr2 + (x0), tmp12, xmask)
    tl.store(out_ptr4 + (x0), tmp18, xmask)
    tl.store(out_ptr6 + (x0), tmp24, xmask)
    tmp28 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp25 = tl.load(in_ptr0 + (x0 + 960*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp26 = tmp25 - tmp2
        tmp27 = tmp26 * tmp12
        tmp29 = tmp27 * tmp28
        tmp31 = tmp29 + tmp30
        tmp32 = tl.full([1, 1], 3.0, tl.float32)
        tmp33 = tmp31 + tmp32
        tmp34 = tl.full([1, 1], 0.0, tl.float32)
        tmp35 = tl.maximum(tmp33, tmp34, tl.PropagateNan.ALL)
        tmp36 = tl.full([1, 1], 6.0, tl.float32)
        tmp37 = tl.minimum(tmp35, tmp36, tl.PropagateNan.ALL)
        tmp38 = tmp31 * tmp37
        tmp39 = tl.full([1, 1], 0.16666666666666666, tl.float32)
        tmp40 = tmp38 * tmp39
        tl.store(in_out_ptr0 + (x0 + 960*r0_1), tmp40, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/45/c456vr35i7o4pnk5wdqxjctbmchnjnoqgdt7yjssoe3drcpus32v.py
# Topologically Sorted Source Nodes: [input_115], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
# Source node to ATen node mapping:
#   input_115 => add_243, add_244, add_245, mul_315, mul_316, mul_317, mul_318, mul_319, rsqrt_40, squeeze_120, squeeze_122, var_mean_40
# Graph fragment:
#   %convolution_40 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=convolution_40]
#   %buf427 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=buf427]
#   %getitem_81 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=getitem_81]
#   %copy__121 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=copy__121]
#   %add_244 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=add_244]
#   %copy__122 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=copy__122]
#   %add_245 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=add_245]
#   %var_mean_40 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_40, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_243 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_80, 0.001), kwargs = {})
#   %rsqrt_40 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_243,), kwargs = {})
#   %squeeze_120 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_81, [0, 2, 3]), kwargs = {})
#   %mul_315 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_120, 0.01), kwargs = {})
#   %mul_316 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_268, 0.99), kwargs = {})
#   %add_244 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_315, %mul_316), kwargs = {})
#   %squeeze_122 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_80, [0, 2, 3]), kwargs = {})
#   %mul_317 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_122, 1.0103092783505154), kwargs = {})
#   %mul_318 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_317, 0.01), kwargs = {})
#   %mul_319 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_269, 0.99), kwargs = {})
#   %add_245 : Tensor "f32[960][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_318, %mul_319), kwargs = {})
#   %copy__121 : Tensor "f32[960][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_268, %add_244), kwargs = {})
#   %copy__122 : Tensor "f32[960][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_269, %add_245), kwargs = {})
#   return %getitem_81,%buf427,%rsqrt_40,%add_244,%buf808,%add_245,%buf811
triton_red_fused__native_batch_norm_legit_functional_copy__88 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_copy__88', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1024, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_copy__88', 'mutated_arg_names': ['in_ptr1', 'in_ptr2', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 4, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 414720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_copy__88(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr2, out_ptr4, out_ptr6, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 960*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tmp15 = tl.load(in_ptr1 + (x0), xmask)
    tmp22 = tl.load(in_ptr2 + (x0), xmask)
    tmp8 = tl.full([1, 1], 98.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1, 1], 0.001, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tl.full([1, 1], 0.01, tl.float32)
    tmp14 = tmp2 * tmp13
    tmp16 = tl.full([1, 1], 0.99, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.full([1, 1], 1.0103092783505154, tl.float32)
    tmp20 = tmp9 * tmp19
    tmp21 = tmp20 * tmp13
    tmp23 = tmp22 * tmp16
    tmp24 = tmp21 + tmp23
    tl.store(out_ptr2 + (x0), tmp12, xmask)
    tl.store(out_ptr4 + (x0), tmp18, xmask)
    tl.store(out_ptr6 + (x0), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z2/cz24qx6ylb4h6cqsa3fmglevrbt2fcosloagjj6ttfya4wrufkc7.py
# Topologically Sorted Source Nodes: [input_115, input_116, scale_30], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_115 => add_246, mul_314, mul_320, sub_40, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199
#   input_116 => add_247, clamp_max_22, clamp_min_22, div_22, mul_321
#   scale_30 => mean_6
# Graph fragment:
#   %convolution_40 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=convolution_40]
#   %getitem_81 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=getitem_81]
#   %rsqrt_40 : Tensor "f32[1, 960, 1, 1][960, 1, 960, 960]cuda:0" = PlaceHolder[target=rsqrt_40]
#   %primals_270 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_270]
#   %primals_271 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_271]
#   %add_246 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=add_246]
#   %buf431 : Tensor "f32[2, 960, 1, 1][960, 1, 1920, 1920]cuda:0" = PlaceHolder[target=buf431]
#   %sub_40 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %getitem_81), kwargs = {})
#   %mul_314 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %rsqrt_40), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_270, -1), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_196, -1), kwargs = {})
#   %mul_320 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_314, %unsqueeze_197), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_271, -1), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, -1), kwargs = {})
#   %add_246 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_320, %unsqueeze_199), kwargs = {})
#   %add_247 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_246, 3), kwargs = {})
#   %clamp_min_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_247, 0), kwargs = {})
#   %clamp_max_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_22, 6), kwargs = {})
#   %mul_321 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_246, %clamp_max_22), kwargs = {})
#   %div_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_321, 6), kwargs = {})
#   %mean_6 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_22, [-1, -2], True), kwargs = {})
#   return %add_246,%buf431,%mean_6
triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1159680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    x0 = (xindex % 960)
    x1 = xindex // 960
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 960*r0_2 + 47040*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1, 1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1, 1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tl.full([1, 1], 49.0, tl.float32)
    tmp23 = (tmp21 / tmp22)
    tl.store(out_ptr0 + (x0 + 960*r0_2 + 47040*x1), tmp8, r0_mask & xmask)
    tl.store(in_out_ptr0 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2y/c2ypt36ktzmdsmha7zo7bypeyw3p5p34b36fbnoenp6hvc6uc6hw.py
# Topologically Sorted Source Nodes: [input_116, scale_30, v_12, getitem_24, flatten_25, mul_18, y_24, y_25, scale_31, scale_32], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
# Source node to ATen node mapping:
#   flatten_25 => view_25
#   getitem_24 => unsqueeze_200
#   input_116 => add_247, clamp_max_22, clamp_min_22, div_22, mul_321
#   mul_18 => mul_322
#   scale_30 => mean_6
#   scale_31 => unsqueeze_201, unsqueeze_202
#   scale_32 => relu_17
#   v_12 => view_24
#   y_24 => sum_13
#   y_25 => add_248
# Graph fragment:
#   %mean_6 : Tensor "f32[2, 960, 1, 1][960, 1, 1920, 1920]cuda:0" = PlaceHolder[target=mean_6]
#   %primals_272 : Tensor "f32[240, 960, 1, 1][960, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_272]
#   %sum_13 : Tensor "f32[2, 240][240, 1]cuda:0" = PlaceHolder[target=sum_13]
#   %primals_273 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=primals_273]
#   %add_247 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_246, 3), kwargs = {})
#   %clamp_min_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_247, 0), kwargs = {})
#   %clamp_max_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_22, 6), kwargs = {})
#   %mul_321 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_246, %clamp_max_22), kwargs = {})
#   %div_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_321, 6), kwargs = {})
#   %mean_6 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_22, [-1, -2], True), kwargs = {})
#   %view_24 : Tensor "f32[2, 960][960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_6, [2, 960]), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[2, 1, 960][960, 960, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_24, 1), kwargs = {})
#   %view_25 : Tensor "f32[240, 960][960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_272, [240, 960]), kwargs = {})
#   %mul_322 : Tensor "f32[2, 240, 960][230400, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_200, %view_25), kwargs = {})
#   %sum_13 : Tensor "f32[2, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_322, [-1]), kwargs = {})
#   %add_248 : Tensor "f32[2, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_13, %primals_273), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[2, 240, 1][240, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_248, 2), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[2, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 3), kwargs = {})
#   %relu_17 : Tensor "f32[2, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_202,), kwargs = {})
#   return %sum_13,%relu_17
triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90 = async_compile.triton('triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 4800, 'r0_': 929280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 480
    r0_numel = 960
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
    x1 = xindex // 240
    x0 = (xindex % 240)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 960*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 960*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 0, tl.int32)
    tmp10 = tl.maximum(tmp9, tmp8, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zd/czd2acmfchslbrrezxnzebcugxhqsstfzmrvmpcr4hkaczr4icva.py
# Topologically Sorted Source Nodes: [v_13, getitem_26, flatten_27, mul_19, y_26, y_27], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_27 => view_27
#   getitem_26 => unsqueeze_203
#   mul_19 => mul_323
#   v_13 => view_26
#   y_26 => sum_14
#   y_27 => add_249
# Graph fragment:
#   %relu_17 : Tensor "f32[2, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=relu_17]
#   %primals_274 : Tensor "f32[960, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=primals_274]
#   %sum_14 : Tensor "f32[2, 960][960, 1]cuda:0" = PlaceHolder[target=sum_14]
#   %primals_275 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_275]
#   %view_26 : Tensor "f32[2, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_17, [2, 240]), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[2, 1, 240][240, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_26, 1), kwargs = {})
#   %view_27 : Tensor "f32[960, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%primals_274, [960, 240]), kwargs = {})
#   %mul_323 : Tensor "f32[2, 960, 240][230400, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_203, %view_27), kwargs = {})
#   %sum_14 : Tensor "f32[2, 960][960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_323, [-1]), kwargs = {})
#   %add_249 : Tensor "f32[2, 960][960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_14, %primals_275), kwargs = {})
#   return %sum_14,%add_249
triton_per_fused_add_mul_sum_unsqueeze_view_91 = async_compile.triton('triton_per_fused_add_mul_sum_unsqueeze_view_91', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_sum_unsqueeze_view_91', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 19200, 'r0_': 923520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_sum_unsqueeze_view_91(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 240
    R0_BLOCK: tl.constexpr = 256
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
    x1 = xindex // 960
    x0 = (xindex % 960)
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 240*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 240*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp7 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.sum(tmp5, 1)[:, None].to(tl.float32)
    tmp8 = tmp6 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x7/cx7k4btcdhqzfiqzrsxry7hfyjm2443hf2dkratttastotdcm5d4.py
# Topologically Sorted Source Nodes: [input_116, y_27, scale_33, scale_34, input_117], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_116 => add_247, clamp_max_22, clamp_min_22, div_22, mul_321
#   input_117 => mul_324
#   scale_33 => unsqueeze_204, unsqueeze_205
#   scale_34 => add_250, clamp_max_23, clamp_min_23, div_23
#   y_27 => add_249
# Graph fragment:
#   %add_249 : Tensor "f32[2, 960][960, 1]cuda:0" = PlaceHolder[target=add_249]
#   %add_246 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=add_246]
#   %add_247 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_246, 3), kwargs = {})
#   %clamp_min_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_247, 0), kwargs = {})
#   %clamp_max_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_22, 6), kwargs = {})
#   %mul_321 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_246, %clamp_max_22), kwargs = {})
#   %div_22 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_321, 6), kwargs = {})
#   %add_249 : Tensor "f32[2, 960][960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_14, %primals_275), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[2, 960, 1][960, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_249, 2), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, 3), kwargs = {})
#   %add_250 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_205, 3), kwargs = {})
#   %clamp_min_23 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_250, 0), kwargs = {})
#   %clamp_max_23 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_23, 6), kwargs = {})
#   %div_23 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_23, 6), kwargs = {})
#   %mul_324 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_23, %div_22), kwargs = {})
#   return %mul_324
triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92 = async_compile.triton('triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1136640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 94080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 960)
    x2 = xindex // 47040
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 960*x2), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.full([1], 3.0, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.0, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = tl.full([1], 6.0, tl.float32)
    tmp6 = tl.minimum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp10 = tmp9 + tmp1
    tmp11 = tl.maximum(tmp10, tmp3, tl.PropagateNan.ALL)
    tmp12 = tl.minimum(tmp11, tmp5, tl.PropagateNan.ALL)
    tmp13 = tmp9 * tmp12
    tmp14 = tmp13 * tmp7
    tmp15 = tmp8 * tmp14
    tl.store(in_out_ptr0 + (x3), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xd/cxds23f3izcype3laeh5lwuyarxzq5o5ujqcfbdvp3fhoybi6ha6.py
# Topologically Sorted Source Nodes: [input_119, result_8], Original ATen: [aten._native_batch_norm_legit_functional, aten.add, aten.copy_]
# Source node to ATen node mapping:
#   input_119 => add_252, add_253, add_254, add_255, mul_325, mul_326, mul_327, mul_328, mul_329, mul_330, mul_331, rsqrt_41, squeeze_123, squeeze_125, sub_41, unsqueeze_206, unsqueeze_207, unsqueeze_208, unsqueeze_209, var_mean_41
#   result_8 => add_256
# Graph fragment:
#   %convolution_41 : Tensor "f32[2, 160, 7, 7][7840, 1, 1120, 160]cuda:0" = PlaceHolder[target=convolution_41]
#   %buf440 : Tensor "f32[1, 160, 1, 1][160, 1, 160, 160]cuda:0" = PlaceHolder[target=buf440]
#   %getitem_83 : Tensor "f32[1, 160, 1, 1][160, 1, 160, 160]cuda:0" = PlaceHolder[target=getitem_83]
#   %copy__124 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=copy__124]
#   %add_253 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=add_253]
#   %copy__125 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=copy__125]
#   %add_254 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=add_254]
#   %primals_280 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=primals_280]
#   %primals_281 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=primals_281]
#   %add_235 : Tensor "f32[2, 160, 7, 7][7840, 1, 1120, 160]cuda:0" = PlaceHolder[target=add_235]
#   %var_mean_41 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%convolution_41, [0, 2, 3]), kwargs = {correction: 0, keepdim: True})
#   %add_252 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 0.001), kwargs = {})
#   %rsqrt_41 : Tensor "f32[1, 160, 1, 1][160, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_252,), kwargs = {})
#   %sub_41 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_41, %getitem_83), kwargs = {})
#   %mul_325 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %rsqrt_41), kwargs = {})
#   %squeeze_123 : Tensor "f32[160][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_83, [0, 2, 3]), kwargs = {})
#   %mul_326 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_123, 0.01), kwargs = {})
#   %mul_327 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_278, 0.99), kwargs = {})
#   %add_253 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_326, %mul_327), kwargs = {})
#   %squeeze_125 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dims](args = (%getitem_82, [0, 2, 3]), kwargs = {})
#   %mul_328 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%squeeze_125, 1.0103092783505154), kwargs = {})
#   %mul_329 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_328, 0.01), kwargs = {})
#   %mul_330 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%primals_279, 0.99), kwargs = {})
#   %add_254 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_329, %mul_330), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_280, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %mul_331 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_325, %unsqueeze_207), kwargs = {})
#   %unsqueeze_208 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_281, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %add_255 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_331, %unsqueeze_209), kwargs = {})
#   %add_256 : Tensor "f32[2, 160, 7, 7][7840, 49, 7, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_255, %add_235), kwargs = {})
#   %copy__124 : Tensor "f32[160][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_278, %add_253), kwargs = {})
#   %copy__125 : Tensor "f32[160][1]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_279, %add_254), kwargs = {})
#   return %getitem_83,%buf440,%rsqrt_41,%add_253,%buf816,%add_254,%buf819,%add_256
triton_red_fused__native_batch_norm_legit_functional_add_copy__93 = async_compile.triton('triton_red_fused__native_batch_norm_legit_functional_add_copy__93', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr2': '*fp32', 'out_ptr4': '*fp32', 'out_ptr6': '*fp32', 'out_ptr7': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_functional_add_copy__93', 'mutated_arg_names': ['in_ptr1', 'in_ptr2', 'out_ptr4', 'out_ptr6'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 5, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 258560, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_functional_add_copy__93(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr2, out_ptr4, out_ptr6, out_ptr7, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 160
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 160*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask & xmask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask & xmask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask & xmask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tmp15 = tl.load(in_ptr1 + (x0), xmask)
    tmp22 = tl.load(in_ptr2 + (x0), xmask)
    tmp8 = tl.full([1, 1], 98.0, tl.float32)
    tmp9 = (tmp6 / tmp8)
    tmp10 = tl.full([1, 1], 0.001, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tl.full([1, 1], 0.01, tl.float32)
    tmp14 = tmp2 * tmp13
    tmp16 = tl.full([1, 1], 0.99, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 + tmp17
    tmp19 = tl.full([1, 1], 1.0103092783505154, tl.float32)
    tmp20 = tmp9 * tmp19
    tmp21 = tmp20 * tmp13
    tmp23 = tmp22 * tmp16
    tmp24 = tmp21 + tmp23
    tl.store(out_ptr2 + (x0), tmp12, xmask)
    tl.store(out_ptr4 + (x0), tmp18, xmask)
    tl.store(out_ptr6 + (x0), tmp24, xmask)
    tmp28 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp25 = tl.load(in_ptr0 + (x0 + 160*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp32 = tl.load(in_ptr5 + (x0 + 160*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp26 = tmp25 - tmp2
        tmp27 = tmp26 * tmp12
        tmp29 = tmp27 * tmp28
        tmp31 = tmp29 + tmp30
        tmp33 = tmp31 + tmp32
        tl.store(out_ptr7 + (x0 + 160*r0_1), tmp33, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zn/cznrjrndqcrinwbxie3d2mboukuivy5khewmzg2vwjpajhht6o4b.py
# Topologically Sorted Source Nodes: [input_130, input_131, x], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
# Source node to ATen node mapping:
#   input_130 => add_282, mul_358, mul_364, sub_45, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
#   input_131 => add_283, clamp_max_27, clamp_min_27, div_27, mul_365
#   x => mean_8
# Graph fragment:
#   %convolution_45 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=convolution_45]
#   %getitem_91 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_91]
#   %rsqrt_45 : Tensor "f32[1, 960, 1, 1][960, 1, 1, 1]cuda:0" = PlaceHolder[target=rsqrt_45]
#   %primals_308 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_308]
#   %primals_309 : Tensor "f32[960][1]cuda:0" = PlaceHolder[target=primals_309]
#   %add_282 : Tensor "f32[2, 960, 7, 7][47040, 1, 6720, 960]cuda:0" = PlaceHolder[target=add_282]
#   %buf476 : Tensor "f32[2, 960, 1, 1][960, 1, 1920, 1920]cuda:0" = PlaceHolder[target=buf476]
#   %sub_45 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_45, %getitem_91), kwargs = {})
#   %mul_358 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %rsqrt_45), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_308, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_364 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_358, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[960, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%primals_309, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[960, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_282 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_364, %unsqueeze_231), kwargs = {})
#   %add_283 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_282, 3), kwargs = {})
#   %clamp_min_27 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_283, 0), kwargs = {})
#   %clamp_max_27 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_27, 6), kwargs = {})
#   %mul_365 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_282, %clamp_max_27), kwargs = {})
#   %div_27 : Tensor "f32[2, 960, 7, 7][47040, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_365, 6), kwargs = {})
#   %mean_8 : Tensor "f32[2, 960, 1, 1][960, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   return %add_282,%buf476,%mean_8
triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_94 = async_compile.triton('triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_94', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_94', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 407040, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_94(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 49
    R0_BLOCK: tl.constexpr = 64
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
    x0 = (xindex % 960)
    x1 = xindex // 960
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 960*r0_2 + 47040*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tmp2 * tmp3
    tmp6 = tmp4 * tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tl.full([1, 1], 3.0, tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1, 1], 0.0, tl.float32)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp13 = tl.full([1, 1], 6.0, tl.float32)
    tmp14 = tl.minimum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp15 = tmp8 * tmp14
    tmp16 = tl.full([1, 1], 0.16666666666666666, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tl.full([1, 1], 49.0, tl.float32)
    tmp23 = (tmp21 / tmp22)
    tl.store(in_out_ptr0 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4j/c4julffqfxumbq6h2uu5fs4jjs33yyxxcsklvdudw4h3w5ipi6vl.py
# Topologically Sorted Source Nodes: [input_133, input_134], Original ATen: [aten.hardswish, aten.bernoulli, aten._to_copy, aten.div, aten.mul]
# Source node to ATen node mapping:
#   input_133 => add_284, clamp_max_28, clamp_min_28, div_28, mul_366
#   input_134 => convert_element_type, div_29, inductor_lookup_seed_default, inductor_random_default, lt, mul_367
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[1][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_random_default : Tensor "f32[2, 1280][1280, 1]cuda:0" = PlaceHolder[target=inductor_random_default]
#   %addmm : Tensor "f32[2, 1280][1280, 1]cuda:0" = PlaceHolder[target=addmm]
#   %lt : Tensor "b8[2, 1280][1280, 1]cuda:0" = PlaceHolder[target=lt]
#   %add_284 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%addmm, 3), kwargs = {})
#   %clamp_min_28 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_284, 0), kwargs = {})
#   %clamp_max_28 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_28, 6), kwargs = {})
#   %mul_366 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%addmm, %clamp_max_28), kwargs = {})
#   %div_28 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_366, 6), kwargs = {})
#   %inductor_lookup_seed_default : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 0), kwargs = {})
#   %inductor_random_default : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([2, 1280], %inductor_lookup_seed_default, rand), kwargs = {})
#   %lt : Tensor "b8[2, 1280][1280, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.lt.Scalar](args = (%inductor_random_default, 0.8), kwargs = {})
#   %convert_element_type : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%lt, torch.float32), kwargs = {})
#   %div_29 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Scalar](args = (%convert_element_type, 0.8), kwargs = {})
#   %mul_367 : Tensor "f32[2, 1280][1280, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_28, %div_29), kwargs = {})
#   return %inductor_random_default,%lt,%mul_367
triton_poi_fused__to_copy_bernoulli_div_hardswish_mul_95 = async_compile.triton('triton_poi_fused__to_copy_bernoulli_div_hardswish_mul_95', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'out_ptr1': '*i1', 'out_ptr2': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_bernoulli_div_hardswish_mul_95', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 35840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_bernoulli_div_hardswish_mul_95(in_ptr0, in_ptr1, out_ptr1, out_ptr2, load_seed_offset, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2560
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp5 = tl.load(in_ptr1 + (x0), xmask)
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = (x0).to(tl.int32)
    tmp2 = tl.rand(tmp0, (tmp1).to(tl.uint32))
    tmp3 = tl.full([1], 0.8, tl.float32)
    tmp4 = tmp2 < tmp3
    tmp6 = tl.full([1], 3.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 6.0, tl.float32)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = tmp5 * tmp11
    tmp13 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp14 = tmp12 * tmp13
    tmp15 = tmp4.to(tl.float32)
    tmp16 = tl.full([1], 1.25, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tmp14 * tmp17
    tl.store(out_ptr1 + (x0), tmp4, xmask)
    tl.store(out_ptr2 + (x0), tmp18, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yp/cypecd642f7mza642p4cbmbxlrxs6irzjmrmkoq7u33crhwbyt2z.py
# Topologically Sorted Source Nodes: [add_], Original ATen: [aten.add, aten.copy_]
# Source node to ATen node mapping:
#   add_ => add
# Graph fragment:
#   %copy_ : Tensor "i64[][]cuda:0" = PlaceHolder[target=copy_]
#   %add : Tensor "i64[][]cuda:0" = PlaceHolder[target=add]
#   %add : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_3, 1), kwargs = {})
#   %copy_ : Tensor "i64[][]cuda:0"[num_users=0] = call_function[target=torch.ops.aten.copy_.default](args = (%primals_3, %add), kwargs = {})
#   return %add,%buf485
triton_poi_fused_add_copy__96 = async_compile.triton('triton_poi_fused_add_copy__96', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'out_ptr1': '*i64', 'xnumel': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_copy__96', 'mutated_arg_names': ['in_ptr0', 'out_ptr1'], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_copy__96(in_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.full([1], 1, tl.int64)
    tmp3 = tmp1 + tmp2
    tl.store(out_ptr1 + (tl.full([XBLOCK], 0, tl.int32).broadcast_to(XBLOCK)), tmp3, None)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78, primals_79, primals_80, primals_81, primals_82, primals_83, primals_84, primals_85, primals_86, primals_87, primals_88, primals_89, primals_90, primals_91, primals_92, primals_93, primals_94, primals_95, primals_96, primals_97, primals_98, primals_99, primals_100, primals_101, primals_102, primals_103, primals_104, primals_105, primals_106, primals_107, primals_108, primals_109, primals_110, primals_111, primals_112, primals_113, primals_114, primals_115, primals_116, primals_117, primals_118, primals_119, primals_120, primals_121, primals_122, primals_123, primals_124, primals_125, primals_126, primals_127, primals_128, primals_129, primals_130, primals_131, primals_132, primals_133, primals_134, primals_135, primals_136, primals_137, primals_138, primals_139, primals_140, primals_141, primals_142, primals_143, primals_144, primals_145, primals_146, primals_147, primals_148, primals_149, primals_150, primals_151, primals_152, primals_153, primals_154, primals_155, primals_156, primals_157, primals_158, primals_159, primals_160, primals_161, primals_162, primals_163, primals_164, primals_165, primals_166, primals_167, primals_168, primals_169, primals_170, primals_171, primals_172, primals_173, primals_174, primals_175, primals_176, primals_177, primals_178, primals_179, primals_180, primals_181, primals_182, primals_183, primals_184, primals_185, primals_186, primals_187, primals_188, primals_189, primals_190, primals_191, primals_192, primals_193, primals_194, primals_195, primals_196, primals_197, primals_198, primals_199, primals_200, primals_201, primals_202, primals_203, primals_204, primals_205, primals_206, primals_207, primals_208, primals_209, primals_210, primals_211, primals_212, primals_213, primals_214, primals_215, primals_216, primals_217, primals_218, primals_219, primals_220, primals_221, primals_222, primals_223, primals_224, primals_225, primals_226, primals_227, primals_228, primals_229, primals_230, primals_231, primals_232, primals_233, primals_234, primals_235, primals_236, primals_237, primals_238, primals_239, primals_240, primals_241, primals_242, primals_243, primals_244, primals_245, primals_246, primals_247, primals_248, primals_249, primals_250, primals_251, primals_252, primals_253, primals_254, primals_255, primals_256, primals_257, primals_258, primals_259, primals_260, primals_261, primals_262, primals_263, primals_264, primals_265, primals_266, primals_267, primals_268, primals_269, primals_270, primals_271, primals_272, primals_273, primals_274, primals_275, primals_276, primals_277, primals_278, primals_279, primals_280, primals_281, primals_282, primals_283, primals_284, primals_285, primals_286, primals_287, primals_288, primals_289, primals_290, primals_291, primals_292, primals_293, primals_294, primals_295, primals_296, primals_297, primals_298, primals_299, primals_300, primals_301, primals_302, primals_303, primals_304, primals_305, primals_306, primals_307, primals_308, primals_309, primals_310, primals_311, primals_312, primals_313 = args
        args.clear()
        assert_size_stride(primals_1, (16, 3, 3, 3), (27, 9, 3, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((16, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Unsorted Source Nodes: [], Original ATen: []
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_0.run(primals_1, buf0, 48, 9, stream=raw_stream0)
            del primals_1
            assert_size_stride(primals_2, (2, 3, 224, 224), (150528, 50176, 224, 1), 'input')
            primals_2 = copy_if_misaligned(primals_2)
            buf1 = empty_strided_cuda((2, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Unsorted Source Nodes: [], Original ATen: []
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_1.run(primals_2, buf1, 6, 50176, stream=raw_stream0)
            del primals_2
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf1, buf0, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32, 'torch.ops.aten.convolution.default')
            buf3 = empty_strided_cuda((1, 16, 1, 1, 196), (3136, 1, 3136, 3136, 16), torch.float32)
            buf4 = empty_strided_cuda((1, 16, 1, 1, 196), (3136, 1, 3136, 3136, 16), torch.float32)
            buf5 = empty_strided_cuda((1, 16, 1, 1, 196), (3136, 1, 3136, 3136, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_2.run(buf2, buf3, buf4, buf5, 3136, 128, stream=raw_stream0)
            buf6 = empty_strided_cuda((1, 16, 1, 1, 2), (32, 1, 32, 32, 16), torch.float32)
            buf7 = empty_strided_cuda((1, 16, 1, 1, 2), (32, 1, 32, 32, 16), torch.float32)
            buf8 = empty_strided_cuda((1, 16, 1, 1, 2), (32, 1, 32, 32, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_3.run(buf3, buf4, buf5, buf6, buf7, buf8, 32, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_4, primals_5), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf9 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            buf12 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_2], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__4.run(buf6, buf7, buf8, primals_4, primals_5, buf9, buf12, primals_4, primals_5, 16, 2, stream=raw_stream0)
            del primals_4
            del primals_5
            assert_size_stride_grouped((primals_6, primals_7), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf13 = empty_strided_cuda((2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32)
            buf14 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_5.run(buf14, buf2, buf9, buf12, primals_6, primals_7, 401408, stream=raw_stream0)
            assert_size_stride(primals_8, (16, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf15 = extern_kernels.convolution(buf14, reinterpret_tensor(primals_8, (16, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=16, bias=None)
            assert_tensor_metadata(buf15, (2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32, 'torch.ops.aten.convolution.default')
            buf16 = buf5; del buf5  # reuse
            buf17 = buf4; del buf4  # reuse
            buf18 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_2.run(buf15, buf16, buf17, buf18, 3136, 128, stream=raw_stream0)
            buf19 = buf8; del buf8  # reuse
            buf20 = buf7; del buf7  # reuse
            buf21 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_3.run(buf16, buf17, buf18, buf19, buf20, buf21, 32, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_10, primals_11), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf22 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            buf23 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            buf25 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__6.run(buf19, buf20, buf21, primals_10, primals_11, buf22, buf23, buf25, primals_10, primals_11, 16, 2, stream=raw_stream0)
            del primals_10
            del primals_11
            assert_size_stride_grouped((primals_12, primals_13), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf26 = empty_strided_cuda((2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, input_6], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_7.run(buf15, buf22, buf23, primals_12, primals_13, buf26, 401408, stream=raw_stream0)
            del primals_13
            assert_size_stride(primals_14, (16, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_7], Original ATen: [aten.convolution]
            buf27 = extern_kernels.convolution(buf26, reinterpret_tensor(primals_14, (16, 16, 1, 1), (16, 1, 16, 16), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32, 'torch.ops.aten.convolution.default')
            buf28 = buf18; del buf18  # reuse
            buf29 = buf17; del buf17  # reuse
            buf30 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [input_8], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_2.run(buf27, buf28, buf29, buf30, 3136, 128, stream=raw_stream0)
            buf31 = buf21; del buf21  # reuse
            buf32 = buf20; del buf20  # reuse
            buf33 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [input_8], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_3.run(buf28, buf29, buf30, buf31, buf32, buf33, 32, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_16, primals_17), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf34 = buf23; del buf23  # reuse
            buf35 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            buf37 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_8], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__6.run(buf31, buf32, buf33, primals_16, primals_17, buf34, buf35, buf37, primals_16, primals_17, 16, 2, stream=raw_stream0)
            del buf31
            del buf32
            del buf33
            del primals_16
            del primals_17
            assert_size_stride_grouped((primals_18, primals_19), ((16, ), (16, )), ((1, ), (1, )), 'input')
            buf38 = empty_strided_cuda((2, 16, 112, 112), (200704, 1, 1792, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_8, result], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_8.run(buf27, buf34, buf35, primals_18, primals_19, buf14, buf38, 401408, stream=raw_stream0)
            del buf35
            del primals_19
            assert_size_stride(primals_20, (64, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten.convolution]
            buf39 = extern_kernels.convolution(buf38, reinterpret_tensor(primals_20, (64, 16, 1, 1), (16, 1, 16, 16), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf39, (2, 64, 112, 112), (802816, 1, 7168, 64), torch.float32, 'torch.ops.aten.convolution.default')
            buf40 = empty_strided_cuda((1, 64, 1, 1, 196), (12544, 1, 12544, 12544, 64), torch.float32)
            buf41 = empty_strided_cuda((1, 64, 1, 1, 196), (12544, 1, 12544, 12544, 64), torch.float32)
            buf42 = empty_strided_cuda((1, 64, 1, 1, 196), (12544, 1, 12544, 12544, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_9.run(buf39, buf40, buf41, buf42, 12544, 128, stream=raw_stream0)
            buf43 = empty_strided_cuda((1, 64, 1, 1, 2), (128, 1, 128, 128, 64), torch.float32)
            buf44 = empty_strided_cuda((1, 64, 1, 1, 2), (128, 1, 128, 128, 64), torch.float32)
            buf45 = empty_strided_cuda((1, 64, 1, 1, 2), (128, 1, 128, 128, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_10.run(buf40, buf41, buf42, buf43, buf44, buf45, 128, 98, stream=raw_stream0)
            del buf40
            del buf41
            del buf42
            assert_size_stride_grouped((primals_22, primals_23), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf46 = empty_strided_cuda((1, 64, 1, 1), (64, 1, 64, 64), torch.float32)
            buf47 = empty_strided_cuda((1, 64, 1, 1), (64, 1, 64, 64), torch.float32)
            buf49 = empty_strided_cuda((1, 64, 1, 1), (64, 1, 64, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__11.run(buf43, buf44, buf45, primals_22, primals_23, buf46, buf47, buf49, primals_22, primals_23, 64, 2, stream=raw_stream0)
            del buf43
            del buf44
            del buf45
            del primals_22
            del primals_23
            assert_size_stride_grouped((primals_24, primals_25), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf50 = empty_strided_cuda((2, 64, 112, 112), (802816, 1, 7168, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_12.run(buf39, buf46, buf47, primals_24, primals_25, buf50, 1605632, stream=raw_stream0)
            del primals_25
            assert_size_stride(primals_26, (64, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12], Original ATen: [aten.convolution]
            buf51 = extern_kernels.convolution(buf50, reinterpret_tensor(primals_26, (64, 1, 3, 3), (9, 1, 3, 1), 0), stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=64, bias=None)
            assert_tensor_metadata(buf51, (2, 64, 56, 56), (200704, 1, 3584, 64), torch.float32, 'torch.ops.aten.convolution.default')
            buf52 = reinterpret_tensor(buf30, (1, 64, 1, 1, 49), (3136, 1, 3136, 3136, 64), 0); del buf30  # reuse
            buf53 = reinterpret_tensor(buf29, (1, 64, 1, 1, 49), (3136, 1, 3136, 3136, 64), 0); del buf29  # reuse
            buf54 = reinterpret_tensor(buf28, (1, 64, 1, 1, 49), (3136, 1, 3136, 3136, 64), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_13.run(buf51, buf52, buf53, buf54, 3136, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_28, primals_29), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf55 = buf47; del buf47  # reuse
            buf56 = empty_strided_cuda((1, 64, 1, 1), (64, 1, 64, 64), torch.float32)
            buf58 = empty_strided_cuda((1, 64, 1, 1), (64, 1, 64, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__14.run(buf52, buf53, buf54, primals_28, primals_29, buf55, buf56, buf58, primals_28, primals_29, 64, 49, stream=raw_stream0)
            del buf52
            del buf53
            del buf54
            del primals_28
            del primals_29
            assert_size_stride_grouped((primals_30, primals_31), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf59 = empty_strided_cuda((2, 64, 56, 56), (200704, 1, 3584, 64), torch.float32)
            # Topologically Sorted Source Nodes: [input_13, input_14], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_15.run(buf51, buf55, buf56, primals_30, primals_31, buf59, 401408, stream=raw_stream0)
            del primals_31
            assert_size_stride(primals_32, (24, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15], Original ATen: [aten.convolution]
            buf60 = extern_kernels.convolution(buf59, reinterpret_tensor(primals_32, (24, 64, 1, 1), (64, 1, 64, 64), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf60, (2, 24, 56, 56), (75264, 1, 1344, 24), torch.float32, 'torch.ops.aten.convolution.default')
            buf61 = empty_strided_cuda((1, 24, 1, 1, 49), (1176, 1, 1176, 1176, 24), torch.float32)
            buf62 = empty_strided_cuda((1, 24, 1, 1, 49), (1176, 1, 1176, 1176, 24), torch.float32)
            buf63 = empty_strided_cuda((1, 24, 1, 1, 49), (1176, 1, 1176, 1176, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_16.run(buf60, buf61, buf62, buf63, 1176, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_34, primals_35), ((24, ), (24, )), ((1, ), (1, )), 'input')
            buf64 = empty_strided_cuda((1, 24, 1, 1), (24, 1, 24, 24), torch.float32)
            buf65 = empty_strided_cuda((1, 24, 1, 1), (24, 1, 24, 24), torch.float32)
            buf67 = empty_strided_cuda((1, 24, 1, 1), (24, 1, 24, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__17.run(buf61, buf62, buf63, primals_34, primals_35, buf64, buf65, buf67, primals_34, primals_35, 24, 49, stream=raw_stream0)
            del primals_34
            del primals_35
            assert_size_stride_grouped((primals_36, primals_37), ((24, ), (24, )), ((1, ), (1, )), 'input')
            buf68 = empty_strided_cuda((2, 24, 56, 56), (75264, 1, 1344, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_18.run(buf60, buf64, buf65, primals_36, primals_37, buf68, 150528, stream=raw_stream0)
            del primals_37
            assert_size_stride(primals_38, (72, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_17], Original ATen: [aten.convolution]
            buf69 = extern_kernels.convolution(buf68, reinterpret_tensor(primals_38, (72, 24, 1, 1), (24, 1, 24, 24), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf69, (2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32, 'torch.ops.aten.convolution.default')
            buf70 = empty_strided_cuda((1, 72, 1, 1, 49), (3528, 1, 3528, 3528, 72), torch.float32)
            buf71 = empty_strided_cuda((1, 72, 1, 1, 49), (3528, 1, 3528, 3528, 72), torch.float32)
            buf72 = empty_strided_cuda((1, 72, 1, 1, 49), (3528, 1, 3528, 3528, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_19.run(buf69, buf70, buf71, buf72, 3528, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_40, primals_41), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf73 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            buf74 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            buf76 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__20.run(buf70, buf71, buf72, primals_40, primals_41, buf73, buf74, buf76, primals_40, primals_41, 72, 49, stream=raw_stream0)
            del primals_40
            del primals_41
            assert_size_stride_grouped((primals_42, primals_43), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf77 = empty_strided_cuda((2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_21.run(buf69, buf73, buf74, primals_42, primals_43, buf77, 451584, stream=raw_stream0)
            del primals_43
            assert_size_stride(primals_44, (72, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_20], Original ATen: [aten.convolution]
            buf78 = extern_kernels.convolution(buf77, reinterpret_tensor(primals_44, (72, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=72, bias=None)
            assert_tensor_metadata(buf78, (2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32, 'torch.ops.aten.convolution.default')
            buf79 = buf72; del buf72  # reuse
            buf80 = buf71; del buf71  # reuse
            buf81 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_21], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_19.run(buf78, buf79, buf80, buf81, 3528, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_46, primals_47), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf82 = buf74; del buf74  # reuse
            buf83 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            buf85 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_21], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__20.run(buf79, buf80, buf81, primals_46, primals_47, buf82, buf83, buf85, primals_46, primals_47, 72, 49, stream=raw_stream0)
            del primals_46
            del primals_47
            assert_size_stride_grouped((primals_48, primals_49), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf86 = empty_strided_cuda((2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, input_22], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_21.run(buf78, buf82, buf83, primals_48, primals_49, buf86, 451584, stream=raw_stream0)
            del primals_49
            assert_size_stride(primals_50, (24, 72, 1, 1), (72, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_23], Original ATen: [aten.convolution]
            buf87 = extern_kernels.convolution(buf86, reinterpret_tensor(primals_50, (24, 72, 1, 1), (72, 1, 72, 72), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf87, (2, 24, 56, 56), (75264, 1, 1344, 24), torch.float32, 'torch.ops.aten.convolution.default')
            buf88 = buf63; del buf63  # reuse
            buf89 = buf62; del buf62  # reuse
            buf90 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_16.run(buf87, buf88, buf89, buf90, 1176, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_52, primals_53), ((24, ), (24, )), ((1, ), (1, )), 'input')
            buf91 = buf65; del buf65  # reuse
            buf92 = empty_strided_cuda((1, 24, 1, 1), (24, 1, 24, 24), torch.float32)
            buf94 = empty_strided_cuda((1, 24, 1, 1), (24, 1, 24, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__17.run(buf88, buf89, buf90, primals_52, primals_53, buf91, buf92, buf94, primals_52, primals_53, 24, 49, stream=raw_stream0)
            del buf88
            del buf89
            del buf90
            del primals_52
            del primals_53
            assert_size_stride_grouped((primals_54, primals_55), ((24, ), (24, )), ((1, ), (1, )), 'input')
            buf95 = empty_strided_cuda((2, 24, 56, 56), (75264, 1, 1344, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_24, result_1], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_22.run(buf87, buf91, buf92, primals_54, primals_55, buf68, buf95, 150528, stream=raw_stream0)
            del buf92
            del primals_55
            assert_size_stride(primals_56, (72, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_25], Original ATen: [aten.convolution]
            buf96 = extern_kernels.convolution(buf95, reinterpret_tensor(primals_56, (72, 24, 1, 1), (24, 1, 24, 24), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf96, (2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32, 'torch.ops.aten.convolution.default')
            buf97 = buf81; del buf81  # reuse
            buf98 = buf80; del buf80  # reuse
            buf99 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [input_26], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_19.run(buf96, buf97, buf98, buf99, 3528, 128, stream=raw_stream0)
            assert_size_stride_grouped((primals_58, primals_59), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf100 = buf83; del buf83  # reuse
            buf101 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            buf103 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_26], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__20.run(buf97, buf98, buf99, primals_58, primals_59, buf100, buf101, buf103, primals_58, primals_59, 72, 49, stream=raw_stream0)
            del buf97
            del buf98
            del buf99
            del primals_58
            del primals_59
            assert_size_stride_grouped((primals_60, primals_61), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf104 = empty_strided_cuda((2, 72, 56, 56), (225792, 1, 4032, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_26, input_27], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_21.run(buf96, buf100, buf101, primals_60, primals_61, buf104, 451584, stream=raw_stream0)
            del primals_61
            assert_size_stride(primals_62, (72, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_28], Original ATen: [aten.convolution]
            buf105 = extern_kernels.convolution(buf104, reinterpret_tensor(primals_62, (72, 1, 5, 5), (25, 1, 5, 1), 0), stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=72, bias=None)
            assert_tensor_metadata(buf105, (2, 72, 28, 28), (56448, 1, 2016, 72), torch.float32, 'torch.ops.aten.convolution.default')
            buf106 = empty_strided_cuda((1, 72, 1, 1, 13), (936, 1, 936, 936, 72), torch.float32)
            buf107 = empty_strided_cuda((1, 72, 1, 1, 13), (936, 1, 936, 936, 72), torch.float32)
            buf108 = empty_strided_cuda((1, 72, 1, 1, 13), (936, 1, 936, 936, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_23.run(buf105, buf106, buf107, buf108, 936, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_64, primals_65), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf109 = buf101; del buf101  # reuse
            buf112 = empty_strided_cuda((1, 72, 1, 1), (72, 1, 72, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__24.run(buf106, buf107, buf108, primals_64, primals_65, buf109, buf112, primals_64, primals_65, 72, 13, stream=raw_stream0)
            del buf106
            del buf107
            del buf108
            del primals_64
            del primals_65
            assert_size_stride_grouped((primals_66, primals_67), ((72, ), (72, )), ((1, ), (1, )), 'input')
            buf113 = empty_strided_cuda((2, 72, 28, 28), (56448, 1, 2016, 72), torch.float32)
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_25.run(buf105, buf109, buf112, primals_66, primals_67, buf113, 112896, stream=raw_stream0)
            buf114 = empty_strided_cuda((2, 72, 1, 1, 7), (504, 1, 1008, 1008, 72), torch.float32)
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_26.run(buf113, buf114, 1008, 112, stream=raw_stream0)
            buf115 = empty_strided_cuda((2, 72, 1, 1), (72, 1, 144, 144), torch.float32)
            buf116 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_27.run(buf116, buf114, 144, 7, stream=raw_stream0)
            del buf114
            assert_size_stride_grouped((primals_68, primals_69), ((24, 72, 1, 1), (24, )), ((72, 1, 1, 1), (1, )), 'input')
            buf117 = empty_strided_cuda((2, 24), (24, 1), torch.float32)
            buf118 = reinterpret_tensor(buf117, (2, 24, 1, 1), (24, 1, 24, 24), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [scale, v, getitem, flatten_1, mul, y, y_1, scale_1, scale_2], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_28.run(buf118, buf116, primals_68, primals_69, 48, 72, stream=raw_stream0)
            del primals_69
            assert_size_stride_grouped((primals_70, primals_71), ((72, 24, 1, 1), (72, )), ((24, 1, 1, 1), (1, )), 'input')
            buf119 = empty_strided_cuda((2, 72), (72, 1), torch.float32)
            buf120 = buf119; del buf119  # reuse
            # Topologically Sorted Source Nodes: [v_1, getitem_2, flatten_3, mul_1, y_2, y_3], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_29.run(buf120, buf118, primals_70, primals_71, 144, 24, stream=raw_stream0)
            del primals_71
            buf121 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [y_3, scale_3, scale_4, input_31], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_unsqueeze_30.run(buf121, buf120, 112896, stream=raw_stream0)
            assert_size_stride(primals_72, (40, 72, 1, 1), (72, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_32], Original ATen: [aten.convolution]
            buf122 = extern_kernels.convolution(buf121, reinterpret_tensor(primals_72, (40, 72, 1, 1), (72, 1, 72, 72), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf122, (2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32, 'torch.ops.aten.convolution.default')
            buf123 = empty_strided_cuda((1, 40, 1, 1, 13), (520, 1, 520, 520, 40), torch.float32)
            buf124 = empty_strided_cuda((1, 40, 1, 1, 13), (520, 1, 520, 520, 40), torch.float32)
            buf125 = empty_strided_cuda((1, 40, 1, 1, 13), (520, 1, 520, 520, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_31.run(buf122, buf123, buf124, buf125, 520, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_74, primals_75), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf126 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            buf127 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            buf129 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__32.run(buf123, buf124, buf125, primals_74, primals_75, buf126, buf127, buf129, primals_74, primals_75, 40, 13, stream=raw_stream0)
            del primals_74
            del primals_75
            assert_size_stride_grouped((primals_76, primals_77), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf130 = empty_strided_cuda((2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_33], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_33.run(buf122, buf126, buf127, primals_76, primals_77, buf130, 62720, stream=raw_stream0)
            del primals_77
            assert_size_stride(primals_78, (120, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_34], Original ATen: [aten.convolution]
            buf131 = extern_kernels.convolution(buf130, reinterpret_tensor(primals_78, (120, 40, 1, 1), (40, 1, 40, 40), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf131, (2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32, 'torch.ops.aten.convolution.default')
            buf132 = empty_strided_cuda((1, 120, 1, 1, 13), (1560, 1, 1560, 1560, 120), torch.float32)
            buf133 = empty_strided_cuda((1, 120, 1, 1, 13), (1560, 1, 1560, 1560, 120), torch.float32)
            buf134 = empty_strided_cuda((1, 120, 1, 1, 13), (1560, 1, 1560, 1560, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_34.run(buf131, buf132, buf133, buf134, 1560, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_80, primals_81), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf135 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            buf136 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            buf138 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__35.run(buf132, buf133, buf134, primals_80, primals_81, buf135, buf136, buf138, primals_80, primals_81, 120, 13, stream=raw_stream0)
            del primals_80
            del primals_81
            assert_size_stride_grouped((primals_82, primals_83), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf139 = empty_strided_cuda((2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_35, input_36], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_36.run(buf131, buf135, buf136, primals_82, primals_83, buf139, 188160, stream=raw_stream0)
            del primals_83
            assert_size_stride(primals_84, (120, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_37], Original ATen: [aten.convolution]
            buf140 = extern_kernels.convolution(buf139, reinterpret_tensor(primals_84, (120, 1, 5, 5), (25, 1, 5, 1), 0), stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=120, bias=None)
            assert_tensor_metadata(buf140, (2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32, 'torch.ops.aten.convolution.default')
            buf141 = buf134; del buf134  # reuse
            buf142 = buf133; del buf133  # reuse
            buf143 = buf132; del buf132  # reuse
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_34.run(buf140, buf141, buf142, buf143, 1560, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_86, primals_87), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf144 = buf136; del buf136  # reuse
            buf147 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__37.run(buf141, buf142, buf143, primals_86, primals_87, buf144, buf147, primals_86, primals_87, 120, 13, stream=raw_stream0)
            del primals_86
            del primals_87
            assert_size_stride_grouped((primals_88, primals_89), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf148 = empty_strided_cuda((2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_38.run(buf140, buf144, buf147, primals_88, primals_89, buf148, 188160, stream=raw_stream0)
            buf149 = empty_strided_cuda((2, 120, 1, 1, 7), (840, 1, 1680, 1680, 120), torch.float32)
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_39.run(buf148, buf149, 1680, 112, stream=raw_stream0)
            buf150 = empty_strided_cuda((2, 120, 1, 1), (120, 1, 240, 240), torch.float32)
            buf151 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_40.run(buf151, buf149, 240, 7, stream=raw_stream0)
            assert_size_stride_grouped((primals_90, primals_91), ((32, 120, 1, 1), (32, )), ((120, 1, 1, 1), (1, )), 'input')
            buf152 = reinterpret_tensor(buf56, (2, 32), (32, 1), 0); del buf56  # reuse
            buf153 = reinterpret_tensor(buf152, (2, 32, 1, 1), (32, 1, 32, 32), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [scale_5, v_2, getitem_4, flatten_5, mul_3, y_4, y_5, scale_6, scale_7], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41.run(buf153, buf151, primals_90, primals_91, 64, 120, stream=raw_stream0)
            del primals_91
            assert_size_stride_grouped((primals_92, primals_93), ((120, 32, 1, 1), (120, )), ((32, 1, 1, 1), (1, )), 'input')
            buf154 = empty_strided_cuda((2, 120), (120, 1), torch.float32)
            buf155 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [v_3, getitem_6, flatten_7, mul_4, y_6, y_7], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_42.run(buf155, buf153, primals_92, primals_93, 240, 32, stream=raw_stream0)
            del primals_93
            buf156 = buf148; del buf148  # reuse
            # Topologically Sorted Source Nodes: [y_7, scale_8, scale_9, input_40], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43.run(buf156, buf155, 188160, stream=raw_stream0)
            assert_size_stride(primals_94, (40, 120, 1, 1), (120, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_41], Original ATen: [aten.convolution]
            buf157 = extern_kernels.convolution(buf156, reinterpret_tensor(primals_94, (40, 120, 1, 1), (120, 1, 120, 120), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf157, (2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32, 'torch.ops.aten.convolution.default')
            buf158 = buf125; del buf125  # reuse
            buf159 = buf124; del buf124  # reuse
            buf160 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_42], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_31.run(buf157, buf158, buf159, buf160, 520, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_96, primals_97), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf161 = buf127; del buf127  # reuse
            buf162 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            buf164 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_42], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__32.run(buf158, buf159, buf160, primals_96, primals_97, buf161, buf162, buf164, primals_96, primals_97, 40, 13, stream=raw_stream0)
            del primals_96
            del primals_97
            assert_size_stride_grouped((primals_98, primals_99), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf165 = empty_strided_cuda((2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_42, result_2], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_44.run(buf157, buf161, buf162, primals_98, primals_99, buf130, buf165, 62720, stream=raw_stream0)
            del primals_99
            assert_size_stride(primals_100, (120, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_43], Original ATen: [aten.convolution]
            buf166 = extern_kernels.convolution(buf165, reinterpret_tensor(primals_100, (120, 40, 1, 1), (40, 1, 40, 40), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf166, (2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32, 'torch.ops.aten.convolution.default')
            buf167 = buf143; del buf143  # reuse
            buf168 = buf142; del buf142  # reuse
            buf169 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [input_44], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_34.run(buf166, buf167, buf168, buf169, 1560, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_102, primals_103), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf170 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            buf171 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            buf173 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_44], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__35.run(buf167, buf168, buf169, primals_102, primals_103, buf170, buf171, buf173, primals_102, primals_103, 120, 13, stream=raw_stream0)
            del primals_102
            del primals_103
            assert_size_stride_grouped((primals_104, primals_105), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf174 = empty_strided_cuda((2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_44, input_45], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_36.run(buf166, buf170, buf171, primals_104, primals_105, buf174, 188160, stream=raw_stream0)
            del primals_105
            assert_size_stride(primals_106, (120, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_46], Original ATen: [aten.convolution]
            buf175 = extern_kernels.convolution(buf174, reinterpret_tensor(primals_106, (120, 1, 5, 5), (25, 1, 5, 1), 0), stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=120, bias=None)
            assert_tensor_metadata(buf175, (2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32, 'torch.ops.aten.convolution.default')
            buf176 = buf169; del buf169  # reuse
            buf177 = buf168; del buf168  # reuse
            buf178 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_34.run(buf175, buf176, buf177, buf178, 1560, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_108, primals_109), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf179 = buf171; del buf171  # reuse
            buf182 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__37.run(buf176, buf177, buf178, primals_108, primals_109, buf179, buf182, primals_108, primals_109, 120, 13, stream=raw_stream0)
            del buf176
            del buf177
            del buf178
            del primals_108
            del primals_109
            assert_size_stride_grouped((primals_110, primals_111), ((120, ), (120, )), ((1, ), (1, )), 'input')
            buf183 = empty_strided_cuda((2, 120, 28, 28), (94080, 1, 3360, 120), torch.float32)
            # Topologically Sorted Source Nodes: [input_47, input_48], Original ATen: [aten._native_batch_norm_legit_functional, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_relu_38.run(buf175, buf179, buf182, primals_110, primals_111, buf183, 188160, stream=raw_stream0)
            buf184 = buf149; del buf149  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_39.run(buf183, buf184, 1680, 112, stream=raw_stream0)
            buf185 = empty_strided_cuda((2, 120, 1, 1), (120, 1, 240, 240), torch.float32)
            buf186 = buf185; del buf185  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_40.run(buf186, buf184, 240, 7, stream=raw_stream0)
            del buf184
            assert_size_stride_grouped((primals_112, primals_113), ((32, 120, 1, 1), (32, )), ((120, 1, 1, 1), (1, )), 'input')
            buf187 = empty_strided_cuda((2, 32), (32, 1), torch.float32)
            buf188 = reinterpret_tensor(buf187, (2, 32, 1, 1), (32, 1, 32, 32), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [scale_10, v_4, getitem_8, flatten_9, mul_6, y_8, y_9, scale_11, scale_12], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mean_mul_relu_sum_unsqueeze_view_41.run(buf188, buf186, primals_112, primals_113, 64, 120, stream=raw_stream0)
            del primals_113
            assert_size_stride_grouped((primals_114, primals_115), ((120, 32, 1, 1), (120, )), ((32, 1, 1, 1), (1, )), 'input')
            buf189 = empty_strided_cuda((2, 120), (120, 1), torch.float32)
            buf190 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [v_5, getitem_10, flatten_11, mul_7, y_10, y_11], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_42.run(buf190, buf188, primals_114, primals_115, 240, 32, stream=raw_stream0)
            del primals_115
            buf191 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [y_11, scale_13, scale_14, input_49], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_unsqueeze_43.run(buf191, buf190, 188160, stream=raw_stream0)
            assert_size_stride(primals_116, (40, 120, 1, 1), (120, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_50], Original ATen: [aten.convolution]
            buf192 = extern_kernels.convolution(buf191, reinterpret_tensor(primals_116, (40, 120, 1, 1), (120, 1, 120, 120), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf192, (2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32, 'torch.ops.aten.convolution.default')
            buf193 = buf160; del buf160  # reuse
            buf194 = buf159; del buf159  # reuse
            buf195 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_31.run(buf192, buf193, buf194, buf195, 520, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_118, primals_119), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf196 = buf162; del buf162  # reuse
            buf197 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            buf199 = empty_strided_cuda((1, 40, 1, 1), (40, 1, 40, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__32.run(buf193, buf194, buf195, primals_118, primals_119, buf196, buf197, buf199, primals_118, primals_119, 40, 13, stream=raw_stream0)
            del buf193
            del buf194
            del buf195
            del primals_118
            del primals_119
            assert_size_stride_grouped((primals_120, primals_121), ((40, ), (40, )), ((1, ), (1, )), 'input')
            buf200 = empty_strided_cuda((2, 40, 28, 28), (31360, 1, 1120, 40), torch.float32)
            # Topologically Sorted Source Nodes: [input_51, result_3], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_44.run(buf192, buf196, buf197, primals_120, primals_121, buf165, buf200, 62720, stream=raw_stream0)
            del buf197
            del primals_121
            assert_size_stride(primals_122, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_52], Original ATen: [aten.convolution]
            buf201 = extern_kernels.convolution(buf200, reinterpret_tensor(primals_122, (240, 40, 1, 1), (40, 1, 40, 40), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf201, (2, 240, 28, 28), (188160, 1, 6720, 240), torch.float32, 'torch.ops.aten.convolution.default')
            buf202 = empty_strided_cuda((1, 240, 1, 1, 13), (3120, 1, 3120, 3120, 240), torch.float32)
            buf203 = empty_strided_cuda((1, 240, 1, 1, 13), (3120, 1, 3120, 3120, 240), torch.float32)
            buf204 = empty_strided_cuda((1, 240, 1, 1, 13), (3120, 1, 3120, 3120, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_53], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_45.run(buf201, buf202, buf203, buf204, 3120, 121, stream=raw_stream0)
            assert_size_stride_grouped((primals_124, primals_125), ((240, ), (240, )), ((1, ), (1, )), 'input')
            buf205 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            buf208 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_53], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__46.run(buf202, buf203, buf204, primals_124, primals_125, buf205, buf208, primals_124, primals_125, 240, 13, stream=raw_stream0)
            del buf202
            del buf203
            del buf204
            del primals_124
            del primals_125
            assert_size_stride_grouped((primals_126, primals_127), ((240, ), (240, )), ((1, ), (1, )), 'input')
            buf209 = empty_strided_cuda((2, 240, 28, 28), (188160, 1, 6720, 240), torch.float32)
            buf210 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_47.run(buf210, buf201, buf205, buf208, primals_126, primals_127, 376320, stream=raw_stream0)
            assert_size_stride(primals_128, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_55], Original ATen: [aten.convolution]
            buf211 = extern_kernels.convolution(buf210, reinterpret_tensor(primals_128, (240, 1, 3, 3), (9, 1, 3, 1), 0), stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf211, (2, 240, 14, 14), (47040, 1, 3360, 240), torch.float32, 'torch.ops.aten.convolution.default')
            buf212 = empty_strided_cuda((1, 240, 1, 1, 4), (960, 1, 960, 960, 240), torch.float32)
            buf213 = empty_strided_cuda((1, 240, 1, 1, 4), (960, 1, 960, 960, 240), torch.float32)
            buf214 = empty_strided_cuda((1, 240, 1, 1, 4), (960, 1, 960, 960, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_48.run(buf211, buf212, buf213, buf214, 960, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_130, primals_131), ((240, ), (240, )), ((1, ), (1, )), 'input')
            buf215 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            buf218 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__49.run(buf212, buf213, buf214, primals_130, primals_131, buf215, buf218, primals_130, primals_131, 240, 4, stream=raw_stream0)
            del primals_130
            del primals_131
            assert_size_stride_grouped((primals_132, primals_133), ((240, ), (240, )), ((1, ), (1, )), 'input')
            buf219 = empty_strided_cuda((2, 240, 14, 14), (47040, 1, 3360, 240), torch.float32)
            buf220 = buf219; del buf219  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_50.run(buf220, buf211, buf215, buf218, primals_132, primals_133, 94080, stream=raw_stream0)
            assert_size_stride(primals_134, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_58], Original ATen: [aten.convolution]
            buf221 = extern_kernels.convolution(buf220, reinterpret_tensor(primals_134, (80, 240, 1, 1), (240, 1, 240, 240), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf221, (2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            buf222 = empty_strided_cuda((1, 80, 1, 1, 4), (320, 1, 320, 320, 80), torch.float32)
            buf223 = empty_strided_cuda((1, 80, 1, 1, 4), (320, 1, 320, 320, 80), torch.float32)
            buf224 = empty_strided_cuda((1, 80, 1, 1, 4), (320, 1, 320, 320, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_51.run(buf221, buf222, buf223, buf224, 320, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_136, primals_137), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf225 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            buf226 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            buf228 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__52.run(buf222, buf223, buf224, primals_136, primals_137, buf225, buf226, buf228, primals_136, primals_137, 80, 4, stream=raw_stream0)
            del primals_136
            del primals_137
            assert_size_stride_grouped((primals_138, primals_139), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf229 = empty_strided_cuda((2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_53.run(buf221, buf225, buf226, primals_138, primals_139, buf229, 31360, stream=raw_stream0)
            del primals_139
            assert_size_stride(primals_140, (200, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60], Original ATen: [aten.convolution]
            buf230 = extern_kernels.convolution(buf229, reinterpret_tensor(primals_140, (200, 80, 1, 1), (80, 1, 80, 80), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf230, (2, 200, 14, 14), (39200, 1, 2800, 200), torch.float32, 'torch.ops.aten.convolution.default')
            buf231 = empty_strided_cuda((1, 200, 1, 1, 4), (800, 1, 800, 800, 200), torch.float32)
            buf232 = empty_strided_cuda((1, 200, 1, 1, 4), (800, 1, 800, 800, 200), torch.float32)
            buf233 = empty_strided_cuda((1, 200, 1, 1, 4), (800, 1, 800, 800, 200), torch.float32)
            # Topologically Sorted Source Nodes: [input_61], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_54.run(buf230, buf231, buf232, buf233, 800, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_142, primals_143), ((200, ), (200, )), ((1, ), (1, )), 'input')
            buf234 = empty_strided_cuda((1, 200, 1, 1), (200, 1, 200, 200), torch.float32)
            buf237 = empty_strided_cuda((1, 200, 1, 1), (200, 1, 200, 200), torch.float32)
            # Topologically Sorted Source Nodes: [input_61], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__55.run(buf231, buf232, buf233, primals_142, primals_143, buf234, buf237, primals_142, primals_143, 200, 4, stream=raw_stream0)
            del primals_142
            del primals_143
            assert_size_stride_grouped((primals_144, primals_145), ((200, ), (200, )), ((1, ), (1, )), 'input')
            buf238 = empty_strided_cuda((2, 200, 14, 14), (39200, 1, 2800, 200), torch.float32)
            buf239 = buf238; del buf238  # reuse
            # Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_56.run(buf239, buf230, buf234, buf237, primals_144, primals_145, 78400, stream=raw_stream0)
            assert_size_stride(primals_146, (200, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_63], Original ATen: [aten.convolution]
            buf240 = extern_kernels.convolution(buf239, reinterpret_tensor(primals_146, (200, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=200, bias=None)
            assert_tensor_metadata(buf240, (2, 200, 14, 14), (39200, 1, 2800, 200), torch.float32, 'torch.ops.aten.convolution.default')
            buf241 = buf233; del buf233  # reuse
            buf242 = buf232; del buf232  # reuse
            buf243 = buf231; del buf231  # reuse
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_54.run(buf240, buf241, buf242, buf243, 800, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_148, primals_149), ((200, ), (200, )), ((1, ), (1, )), 'input')
            buf244 = empty_strided_cuda((1, 200, 1, 1), (200, 1, 200, 200), torch.float32)
            buf247 = empty_strided_cuda((1, 200, 1, 1), (200, 1, 200, 200), torch.float32)
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__55.run(buf241, buf242, buf243, primals_148, primals_149, buf244, buf247, primals_148, primals_149, 200, 4, stream=raw_stream0)
            del buf241
            del buf242
            del buf243
            del primals_148
            del primals_149
            assert_size_stride_grouped((primals_150, primals_151), ((200, ), (200, )), ((1, ), (1, )), 'input')
            buf248 = empty_strided_cuda((2, 200, 14, 14), (39200, 1, 2800, 200), torch.float32)
            buf249 = buf248; del buf248  # reuse
            # Topologically Sorted Source Nodes: [input_64, input_65], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_56.run(buf249, buf240, buf244, buf247, primals_150, primals_151, 78400, stream=raw_stream0)
            assert_size_stride(primals_152, (80, 200, 1, 1), (200, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66], Original ATen: [aten.convolution]
            buf250 = extern_kernels.convolution(buf249, reinterpret_tensor(primals_152, (80, 200, 1, 1), (200, 1, 200, 200), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf250, (2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            buf251 = buf224; del buf224  # reuse
            buf252 = buf223; del buf223  # reuse
            buf253 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [input_67], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_51.run(buf250, buf251, buf252, buf253, 320, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_154, primals_155), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf254 = buf226; del buf226  # reuse
            buf255 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            buf257 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_67], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__52.run(buf251, buf252, buf253, primals_154, primals_155, buf254, buf255, buf257, primals_154, primals_155, 80, 4, stream=raw_stream0)
            del primals_154
            del primals_155
            assert_size_stride_grouped((primals_156, primals_157), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf258 = empty_strided_cuda((2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_67, result_4], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_57.run(buf250, buf254, buf255, primals_156, primals_157, buf229, buf258, 31360, stream=raw_stream0)
            del primals_157
            assert_size_stride(primals_158, (184, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_68], Original ATen: [aten.convolution]
            buf259 = extern_kernels.convolution(buf258, reinterpret_tensor(primals_158, (184, 80, 1, 1), (80, 1, 80, 80), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf259, (2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32, 'torch.ops.aten.convolution.default')
            buf260 = empty_strided_cuda((1, 184, 1, 1, 4), (736, 1, 736, 736, 184), torch.float32)
            buf261 = empty_strided_cuda((1, 184, 1, 1, 4), (736, 1, 736, 736, 184), torch.float32)
            buf262 = empty_strided_cuda((1, 184, 1, 1, 4), (736, 1, 736, 736, 184), torch.float32)
            # Topologically Sorted Source Nodes: [input_69], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_58.run(buf259, buf260, buf261, buf262, 736, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_160, primals_161), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf263 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            buf266 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            # Topologically Sorted Source Nodes: [input_69], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__59.run(buf260, buf261, buf262, primals_160, primals_161, buf263, buf266, primals_160, primals_161, 184, 4, stream=raw_stream0)
            del primals_160
            del primals_161
            assert_size_stride_grouped((primals_162, primals_163), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf267 = empty_strided_cuda((2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32)
            buf268 = buf267; del buf267  # reuse
            # Topologically Sorted Source Nodes: [input_69, input_70], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_60.run(buf268, buf259, buf263, buf266, primals_162, primals_163, 72128, stream=raw_stream0)
            assert_size_stride(primals_164, (184, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_71], Original ATen: [aten.convolution]
            buf269 = extern_kernels.convolution(buf268, reinterpret_tensor(primals_164, (184, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=184, bias=None)
            assert_tensor_metadata(buf269, (2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32, 'torch.ops.aten.convolution.default')
            buf270 = buf262; del buf262  # reuse
            buf271 = buf261; del buf261  # reuse
            buf272 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [input_72], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_58.run(buf269, buf270, buf271, buf272, 736, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_166, primals_167), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf273 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            buf276 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            # Topologically Sorted Source Nodes: [input_72], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__59.run(buf270, buf271, buf272, primals_166, primals_167, buf273, buf276, primals_166, primals_167, 184, 4, stream=raw_stream0)
            del primals_166
            del primals_167
            assert_size_stride_grouped((primals_168, primals_169), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf277 = empty_strided_cuda((2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32)
            buf278 = buf277; del buf277  # reuse
            # Topologically Sorted Source Nodes: [input_72, input_73], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_60.run(buf278, buf269, buf273, buf276, primals_168, primals_169, 72128, stream=raw_stream0)
            assert_size_stride(primals_170, (80, 184, 1, 1), (184, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_74], Original ATen: [aten.convolution]
            buf279 = extern_kernels.convolution(buf278, reinterpret_tensor(primals_170, (80, 184, 1, 1), (184, 1, 184, 184), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf279, (2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            buf280 = buf253; del buf253  # reuse
            buf281 = buf252; del buf252  # reuse
            buf282 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [input_75], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_51.run(buf279, buf280, buf281, buf282, 320, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_172, primals_173), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf283 = buf255; del buf255  # reuse
            buf284 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            buf286 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_75], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__52.run(buf280, buf281, buf282, primals_172, primals_173, buf283, buf284, buf286, primals_172, primals_173, 80, 4, stream=raw_stream0)
            del primals_172
            del primals_173
            assert_size_stride_grouped((primals_174, primals_175), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf287 = empty_strided_cuda((2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_75, result_5], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_57.run(buf279, buf283, buf284, primals_174, primals_175, buf258, buf287, 31360, stream=raw_stream0)
            del primals_175
            assert_size_stride(primals_176, (184, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_76], Original ATen: [aten.convolution]
            buf288 = extern_kernels.convolution(buf287, reinterpret_tensor(primals_176, (184, 80, 1, 1), (80, 1, 80, 80), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf288, (2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32, 'torch.ops.aten.convolution.default')
            buf289 = buf272; del buf272  # reuse
            buf290 = buf271; del buf271  # reuse
            buf291 = buf270; del buf270  # reuse
            # Topologically Sorted Source Nodes: [input_77], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_58.run(buf288, buf289, buf290, buf291, 736, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_178, primals_179), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf292 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            buf295 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            # Topologically Sorted Source Nodes: [input_77], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__59.run(buf289, buf290, buf291, primals_178, primals_179, buf292, buf295, primals_178, primals_179, 184, 4, stream=raw_stream0)
            del primals_178
            del primals_179
            assert_size_stride_grouped((primals_180, primals_181), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf296 = empty_strided_cuda((2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32)
            buf297 = buf296; del buf296  # reuse
            # Topologically Sorted Source Nodes: [input_77, input_78], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_60.run(buf297, buf288, buf292, buf295, primals_180, primals_181, 72128, stream=raw_stream0)
            assert_size_stride(primals_182, (184, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_79], Original ATen: [aten.convolution]
            buf298 = extern_kernels.convolution(buf297, reinterpret_tensor(primals_182, (184, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=184, bias=None)
            assert_tensor_metadata(buf298, (2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32, 'torch.ops.aten.convolution.default')
            buf299 = buf291; del buf291  # reuse
            buf300 = buf290; del buf290  # reuse
            buf301 = buf289; del buf289  # reuse
            # Topologically Sorted Source Nodes: [input_80], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_58.run(buf298, buf299, buf300, buf301, 736, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_184, primals_185), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf302 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            buf305 = empty_strided_cuda((1, 184, 1, 1), (184, 1, 184, 184), torch.float32)
            # Topologically Sorted Source Nodes: [input_80], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__59.run(buf299, buf300, buf301, primals_184, primals_185, buf302, buf305, primals_184, primals_185, 184, 4, stream=raw_stream0)
            del buf299
            del buf300
            del buf301
            del primals_184
            del primals_185
            assert_size_stride_grouped((primals_186, primals_187), ((184, ), (184, )), ((1, ), (1, )), 'input')
            buf306 = empty_strided_cuda((2, 184, 14, 14), (36064, 1, 2576, 184), torch.float32)
            buf307 = buf306; del buf306  # reuse
            # Topologically Sorted Source Nodes: [input_80, input_81], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_60.run(buf307, buf298, buf302, buf305, primals_186, primals_187, 72128, stream=raw_stream0)
            assert_size_stride(primals_188, (80, 184, 1, 1), (184, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_82], Original ATen: [aten.convolution]
            buf308 = extern_kernels.convolution(buf307, reinterpret_tensor(primals_188, (80, 184, 1, 1), (184, 1, 184, 184), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf308, (2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            buf309 = buf282; del buf282  # reuse
            buf310 = buf281; del buf281  # reuse
            buf311 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_51.run(buf308, buf309, buf310, buf311, 320, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_190, primals_191), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf312 = buf284; del buf284  # reuse
            buf313 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            buf315 = empty_strided_cuda((1, 80, 1, 1), (80, 1, 80, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__52.run(buf309, buf310, buf311, primals_190, primals_191, buf312, buf313, buf315, primals_190, primals_191, 80, 4, stream=raw_stream0)
            del buf309
            del buf310
            del buf311
            del primals_190
            del primals_191
            assert_size_stride_grouped((primals_192, primals_193), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf316 = empty_strided_cuda((2, 80, 14, 14), (15680, 1, 1120, 80), torch.float32)
            # Topologically Sorted Source Nodes: [input_83, result_6], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_57.run(buf308, buf312, buf313, primals_192, primals_193, buf287, buf316, 31360, stream=raw_stream0)
            del buf313
            del primals_193
            assert_size_stride(primals_194, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84], Original ATen: [aten.convolution]
            buf317 = extern_kernels.convolution(buf316, reinterpret_tensor(primals_194, (480, 80, 1, 1), (80, 1, 80, 80), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf317, (2, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            buf318 = empty_strided_cuda((1, 480, 1, 1, 4), (1920, 1, 1920, 1920, 480), torch.float32)
            buf319 = empty_strided_cuda((1, 480, 1, 1, 4), (1920, 1, 1920, 1920, 480), torch.float32)
            buf320 = empty_strided_cuda((1, 480, 1, 1, 4), (1920, 1, 1920, 1920, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_85], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_61.run(buf317, buf318, buf319, buf320, 1920, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_196, primals_197), ((480, ), (480, )), ((1, ), (1, )), 'input')
            buf321 = empty_strided_cuda((1, 480, 1, 1), (480, 1, 480, 480), torch.float32)
            buf324 = empty_strided_cuda((1, 480, 1, 1), (480, 1, 480, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_85], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__62.run(buf318, buf319, buf320, primals_196, primals_197, buf321, buf324, primals_196, primals_197, 480, 4, stream=raw_stream0)
            del primals_196
            del primals_197
            assert_size_stride_grouped((primals_198, primals_199), ((480, ), (480, )), ((1, ), (1, )), 'input')
            buf325 = empty_strided_cuda((2, 480, 14, 14), (94080, 1, 6720, 480), torch.float32)
            buf326 = buf325; del buf325  # reuse
            # Topologically Sorted Source Nodes: [input_85, input_86], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_63.run(buf326, buf317, buf321, buf324, primals_198, primals_199, 188160, stream=raw_stream0)
            assert_size_stride(primals_200, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_87], Original ATen: [aten.convolution]
            buf327 = extern_kernels.convolution(buf326, reinterpret_tensor(primals_200, (480, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf327, (2, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            buf328 = buf320; del buf320  # reuse
            buf329 = buf319; del buf319  # reuse
            buf330 = buf318; del buf318  # reuse
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_61.run(buf327, buf328, buf329, buf330, 1920, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_202, primals_203), ((480, ), (480, )), ((1, ), (1, )), 'input')
            buf331 = empty_strided_cuda((1, 480, 1, 1), (480, 1, 480, 480), torch.float32)
            buf334 = empty_strided_cuda((1, 480, 1, 1), (480, 1, 480, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__62.run(buf328, buf329, buf330, primals_202, primals_203, buf331, buf334, primals_202, primals_203, 480, 4, stream=raw_stream0)
            del primals_202
            del primals_203
            assert_size_stride_grouped((primals_204, primals_205), ((480, ), (480, )), ((1, ), (1, )), 'input')
            buf335 = empty_strided_cuda((2, 480, 14, 14), (94080, 1, 6720, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_64.run(buf327, buf331, buf334, primals_204, primals_205, buf335, 188160, stream=raw_stream0)
            buf336 = reinterpret_tensor(buf330, (2, 480, 1, 1, 2), (960, 1, 1920, 1920, 480), 0); del buf330  # reuse
            # Topologically Sorted Source Nodes: [input_89, scale_15], Original ATen: [aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_hardswish_mean_65.run(buf335, buf336, 1920, 98, stream=raw_stream0)
            buf337 = reinterpret_tensor(buf214, (2, 480, 1, 1), (480, 1, 960, 960), 0); del buf214  # reuse
            buf338 = buf337; del buf337  # reuse
            # Topologically Sorted Source Nodes: [input_89, scale_15], Original ATen: [aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_hardswish_mean_66.run(buf338, buf336, 960, 2, stream=raw_stream0)
            assert_size_stride_grouped((primals_206, primals_207), ((120, 480, 1, 1), (120, )), ((480, 1, 1, 1), (1, )), 'input')
            buf339 = empty_strided_cuda((2, 120), (120, 1), torch.float32)
            buf340 = reinterpret_tensor(buf339, (2, 120, 1, 1), (120, 1, 120, 120), 0); del buf339  # reuse
            # Topologically Sorted Source Nodes: [input_89, scale_15, v_6, getitem_12, flatten_13, mul_9, y_12, y_13, scale_16, scale_17], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_67.run(buf340, buf338, primals_206, primals_207, 240, 480, stream=raw_stream0)
            del primals_207
            assert_size_stride_grouped((primals_208, primals_209), ((480, 120, 1, 1), (480, )), ((120, 1, 1, 1), (1, )), 'input')
            buf341 = reinterpret_tensor(buf213, (2, 480), (480, 1), 0); del buf213  # reuse
            buf342 = buf341; del buf341  # reuse
            # Topologically Sorted Source Nodes: [v_7, getitem_14, flatten_15, mul_10, y_14, y_15], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_68.run(buf342, buf340, primals_208, primals_209, 960, 120, stream=raw_stream0)
            del primals_209
            buf343 = buf335; del buf335  # reuse
            # Topologically Sorted Source Nodes: [input_89, y_15, scale_18, scale_19, input_90], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_69.run(buf343, buf342, 188160, stream=raw_stream0)
            assert_size_stride(primals_210, (112, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_91], Original ATen: [aten.convolution]
            buf344 = extern_kernels.convolution(buf343, reinterpret_tensor(primals_210, (112, 480, 1, 1), (480, 1, 480, 480), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf344, (2, 112, 14, 14), (21952, 1, 1568, 112), torch.float32, 'torch.ops.aten.convolution.default')
            buf345 = empty_strided_cuda((1, 112, 1, 1, 4), (448, 1, 448, 448, 112), torch.float32)
            buf346 = empty_strided_cuda((1, 112, 1, 1, 4), (448, 1, 448, 448, 112), torch.float32)
            buf347 = empty_strided_cuda((1, 112, 1, 1, 4), (448, 1, 448, 448, 112), torch.float32)
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_70.run(buf344, buf345, buf346, buf347, 448, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_212, primals_213), ((112, ), (112, )), ((1, ), (1, )), 'input')
            buf348 = empty_strided_cuda((1, 112, 1, 1), (112, 1, 112, 112), torch.float32)
            buf349 = empty_strided_cuda((1, 112, 1, 1), (112, 1, 112, 112), torch.float32)
            buf351 = empty_strided_cuda((1, 112, 1, 1), (112, 1, 112, 112), torch.float32)
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__71.run(buf345, buf346, buf347, primals_212, primals_213, buf348, buf349, buf351, primals_212, primals_213, 112, 4, stream=raw_stream0)
            del primals_212
            del primals_213
            assert_size_stride_grouped((primals_214, primals_215), ((112, ), (112, )), ((1, ), (1, )), 'input')
            buf352 = empty_strided_cuda((2, 112, 14, 14), (21952, 1, 1568, 112), torch.float32)
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_72.run(buf344, buf348, buf349, primals_214, primals_215, buf352, 43904, stream=raw_stream0)
            del primals_215
            assert_size_stride(primals_216, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93], Original ATen: [aten.convolution]
            buf353 = extern_kernels.convolution(buf352, reinterpret_tensor(primals_216, (672, 112, 1, 1), (112, 1, 112, 112), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf353, (2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            buf354 = empty_strided_cuda((1, 672, 1, 1, 4), (2688, 1, 2688, 2688, 672), torch.float32)
            buf355 = empty_strided_cuda((1, 672, 1, 1, 4), (2688, 1, 2688, 2688, 672), torch.float32)
            buf356 = empty_strided_cuda((1, 672, 1, 1, 4), (2688, 1, 2688, 2688, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_94], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_73.run(buf353, buf354, buf355, buf356, 2688, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_218, primals_219), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf357 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            buf360 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_94], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__74.run(buf354, buf355, buf356, primals_218, primals_219, buf357, buf360, primals_218, primals_219, 672, 4, stream=raw_stream0)
            del primals_218
            del primals_219
            assert_size_stride_grouped((primals_220, primals_221), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf361 = empty_strided_cuda((2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32)
            buf362 = buf361; del buf361  # reuse
            # Topologically Sorted Source Nodes: [input_94, input_95], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_75.run(buf362, buf353, buf357, buf360, primals_220, primals_221, 263424, stream=raw_stream0)
            assert_size_stride(primals_222, (672, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_96], Original ATen: [aten.convolution]
            buf363 = extern_kernels.convolution(buf362, reinterpret_tensor(primals_222, (672, 1, 3, 3), (9, 1, 3, 1), 0), stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf363, (2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            buf364 = buf356; del buf356  # reuse
            buf365 = buf355; del buf355  # reuse
            buf366 = buf354; del buf354  # reuse
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_73.run(buf363, buf364, buf365, buf366, 2688, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_224, primals_225), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf367 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            buf370 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__74.run(buf364, buf365, buf366, primals_224, primals_225, buf367, buf370, primals_224, primals_225, 672, 4, stream=raw_stream0)
            del primals_224
            del primals_225
            assert_size_stride_grouped((primals_226, primals_227), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf371 = empty_strided_cuda((2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_76.run(buf363, buf367, buf370, primals_226, primals_227, buf371, 263424, stream=raw_stream0)
            buf372 = reinterpret_tensor(buf366, (2, 672, 1, 1, 2), (1344, 1, 2688, 2688, 672), 0); del buf366  # reuse
            # Topologically Sorted Source Nodes: [input_98, scale_20], Original ATen: [aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_hardswish_mean_77.run(buf371, buf372, 2688, 98, stream=raw_stream0)
            buf373 = empty_strided_cuda((2, 672, 1, 1), (672, 1, 1344, 1344), torch.float32)
            buf374 = buf373; del buf373  # reuse
            # Topologically Sorted Source Nodes: [input_98, scale_20], Original ATen: [aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_hardswish_mean_78.run(buf374, buf372, 1344, 2, stream=raw_stream0)
            assert_size_stride_grouped((primals_228, primals_229), ((168, 672, 1, 1), (168, )), ((672, 1, 1, 1), (1, )), 'input')
            buf375 = empty_strided_cuda((2, 168), (168, 1), torch.float32)
            buf376 = reinterpret_tensor(buf375, (2, 168, 1, 1), (168, 1, 168, 168), 0); del buf375  # reuse
            # Topologically Sorted Source Nodes: [input_98, scale_20, v_8, getitem_16, flatten_17, mul_12, y_16, y_17, scale_21, scale_22], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79.run(buf376, buf374, primals_228, primals_229, 336, 672, stream=raw_stream0)
            del primals_229
            assert_size_stride_grouped((primals_230, primals_231), ((672, 168, 1, 1), (672, )), ((168, 1, 1, 1), (1, )), 'input')
            buf377 = empty_strided_cuda((2, 672), (672, 1), torch.float32)
            buf378 = buf377; del buf377  # reuse
            # Topologically Sorted Source Nodes: [v_9, getitem_18, flatten_19, mul_13, y_18, y_19], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_80.run(buf378, buf376, primals_230, primals_231, 1344, 168, stream=raw_stream0)
            del primals_231
            buf379 = buf371; del buf371  # reuse
            # Topologically Sorted Source Nodes: [input_98, y_19, scale_23, scale_24, input_99], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_81.run(buf379, buf378, 263424, stream=raw_stream0)
            assert_size_stride(primals_232, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_100], Original ATen: [aten.convolution]
            buf380 = extern_kernels.convolution(buf379, reinterpret_tensor(primals_232, (112, 672, 1, 1), (672, 1, 672, 672), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf380, (2, 112, 14, 14), (21952, 1, 1568, 112), torch.float32, 'torch.ops.aten.convolution.default')
            buf381 = buf347; del buf347  # reuse
            buf382 = buf346; del buf346  # reuse
            buf383 = buf345; del buf345  # reuse
            # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_70.run(buf380, buf381, buf382, buf383, 448, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_234, primals_235), ((112, ), (112, )), ((1, ), (1, )), 'input')
            buf384 = buf349; del buf349  # reuse
            buf385 = empty_strided_cuda((1, 112, 1, 1), (112, 1, 112, 112), torch.float32)
            buf387 = empty_strided_cuda((1, 112, 1, 1), (112, 1, 112, 112), torch.float32)
            # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__71.run(buf381, buf382, buf383, primals_234, primals_235, buf384, buf385, buf387, primals_234, primals_235, 112, 4, stream=raw_stream0)
            del buf381
            del buf382
            del buf383
            del primals_234
            del primals_235
            assert_size_stride_grouped((primals_236, primals_237), ((112, ), (112, )), ((1, ), (1, )), 'input')
            buf388 = empty_strided_cuda((2, 112, 14, 14), (21952, 1, 1568, 112), torch.float32)
            # Topologically Sorted Source Nodes: [input_101, result_7], Original ATen: [aten._native_batch_norm_legit_functional, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_add_82.run(buf380, buf384, buf385, primals_236, primals_237, buf352, buf388, 43904, stream=raw_stream0)
            del buf385
            del primals_237
            assert_size_stride(primals_238, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102], Original ATen: [aten.convolution]
            buf389 = extern_kernels.convolution(buf388, reinterpret_tensor(primals_238, (672, 112, 1, 1), (112, 1, 112, 112), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf389, (2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            buf390 = reinterpret_tensor(buf372, (1, 672, 1, 1, 4), (2688, 1, 2688, 2688, 672), 0); del buf372  # reuse
            buf391 = buf365; del buf365  # reuse
            buf392 = buf364; del buf364  # reuse
            # Topologically Sorted Source Nodes: [input_103], Original ATen: [aten._native_batch_norm_legit_functional]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_73.run(buf389, buf390, buf391, buf392, 2688, 98, stream=raw_stream0)
            assert_size_stride_grouped((primals_240, primals_241), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf393 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            buf396 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_103], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_copy__74.run(buf390, buf391, buf392, primals_240, primals_241, buf393, buf396, primals_240, primals_241, 672, 4, stream=raw_stream0)
            del buf390
            del buf391
            del buf392
            del primals_240
            del primals_241
            assert_size_stride_grouped((primals_242, primals_243), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf397 = empty_strided_cuda((2, 672, 14, 14), (131712, 1, 9408, 672), torch.float32)
            buf398 = buf397; del buf397  # reuse
            # Topologically Sorted Source Nodes: [input_103, input_104], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_functional_hardswish_75.run(buf398, buf389, buf393, buf396, primals_242, primals_243, 263424, stream=raw_stream0)
            assert_size_stride(primals_244, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105], Original ATen: [aten.convolution]
            buf399 = extern_kernels.convolution(buf398, reinterpret_tensor(primals_244, (672, 1, 5, 5), (25, 1, 5, 1), 0), stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf399, (2, 672, 7, 7), (32928, 1, 4704, 672), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_246, primals_247), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf400 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            buf403 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_106], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__83.run(buf399, primals_246, primals_247, buf400, buf403, primals_246, primals_247, 672, 98, stream=raw_stream0)
            del primals_246
            del primals_247
            assert_size_stride_grouped((primals_248, primals_249), ((672, ), (672, )), ((1, ), (1, )), 'input')
            buf404 = empty_strided_cuda((2, 672, 7, 7), (32928, 1, 4704, 672), torch.float32)
            buf405 = empty_strided_cuda((2, 672, 1, 1), (672, 1, 1344, 1344), torch.float32)
            buf406 = buf405; del buf405  # reuse
            # Topologically Sorted Source Nodes: [input_106, input_107, scale_25], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_84.run(buf406, buf399, buf400, buf403, primals_248, primals_249, buf404, 1344, 49, stream=raw_stream0)
            assert_size_stride_grouped((primals_250, primals_251), ((168, 672, 1, 1), (168, )), ((672, 1, 1, 1), (1, )), 'input')
            buf407 = empty_strided_cuda((2, 168), (168, 1), torch.float32)
            buf408 = reinterpret_tensor(buf407, (2, 168, 1, 1), (168, 1, 168, 168), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [input_107, scale_25, v_10, getitem_20, flatten_21, mul_15, y_20, y_21, scale_26, scale_27], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_79.run(buf408, buf406, primals_250, primals_251, 336, 672, stream=raw_stream0)
            del primals_251
            assert_size_stride_grouped((primals_252, primals_253), ((672, 168, 1, 1), (672, )), ((168, 1, 1, 1), (1, )), 'input')
            buf409 = empty_strided_cuda((2, 672), (672, 1), torch.float32)
            buf410 = buf409; del buf409  # reuse
            # Topologically Sorted Source Nodes: [v_11, getitem_22, flatten_23, mul_16, y_22, y_23], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_80.run(buf410, buf408, primals_252, primals_253, 1344, 168, stream=raw_stream0)
            del primals_253
            buf411 = buf404; del buf404  # reuse
            # Topologically Sorted Source Nodes: [input_107, y_23, scale_28, scale_29, input_108], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_85.run(buf411, buf410, 65856, stream=raw_stream0)
            assert_size_stride(primals_254, (160, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_109], Original ATen: [aten.convolution]
            buf412 = extern_kernels.convolution(buf411, reinterpret_tensor(primals_254, (160, 672, 1, 1), (672, 1, 672, 672), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf412, (2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_256, primals_257, primals_258, primals_259), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf413 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf416 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf417 = empty_strided_cuda((2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32)
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__86.run(buf412, primals_256, primals_257, primals_258, primals_259, buf413, buf416, primals_256, primals_257, buf417, 160, 98, stream=raw_stream0)
            del primals_256
            del primals_257
            del primals_259
            assert_size_stride(primals_260, (960, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111], Original ATen: [aten.convolution]
            buf418 = extern_kernels.convolution(buf417, reinterpret_tensor(primals_260, (960, 160, 1, 1), (160, 1, 160, 160), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf418, (2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_262, primals_263, primals_264, primals_265), ((960, ), (960, ), (960, ), (960, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf419 = reinterpret_tensor(buf212, (1, 960, 1, 1), (960, 1, 960, 960), 0); del buf212  # reuse
            buf422 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            buf423 = empty_strided_cuda((2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32)
            buf424 = buf423; del buf423  # reuse
            # Topologically Sorted Source Nodes: [input_112, input_113], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87.run(buf424, buf418, primals_262, primals_263, primals_264, primals_265, buf419, buf422, primals_262, primals_263, 960, 98, stream=raw_stream0)
            del primals_262
            del primals_263
            assert_size_stride(primals_266, (960, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114], Original ATen: [aten.convolution]
            buf425 = extern_kernels.convolution(buf424, reinterpret_tensor(primals_266, (960, 1, 5, 5), (25, 1, 5, 1), 0), stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=960, bias=None)
            assert_tensor_metadata(buf425, (2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_268, primals_269), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf426 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            buf429 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            # Topologically Sorted Source Nodes: [input_115], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__88.run(buf425, primals_268, primals_269, buf426, buf429, primals_268, primals_269, 960, 98, stream=raw_stream0)
            del primals_268
            del primals_269
            assert_size_stride_grouped((primals_270, primals_271), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf430 = empty_strided_cuda((2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32)
            buf431 = reinterpret_tensor(buf336, (2, 960, 1, 1), (960, 1, 1920, 1920), 0); del buf336  # reuse
            buf432 = buf431; del buf431  # reuse
            # Topologically Sorted Source Nodes: [input_115, input_116, scale_30], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89.run(buf432, buf425, buf426, buf429, primals_270, primals_271, buf430, 1920, 49, stream=raw_stream0)
            assert_size_stride_grouped((primals_272, primals_273), ((240, 960, 1, 1), (240, )), ((960, 1, 1, 1), (1, )), 'input')
            buf433 = empty_strided_cuda((2, 240), (240, 1), torch.float32)
            buf434 = reinterpret_tensor(buf433, (2, 240, 1, 1), (240, 1, 240, 240), 0); del buf433  # reuse
            # Topologically Sorted Source Nodes: [input_116, scale_30, v_12, getitem_24, flatten_25, mul_18, y_24, y_25, scale_31, scale_32], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90.run(buf434, buf432, primals_272, primals_273, 480, 960, stream=raw_stream0)
            del primals_273
            assert_size_stride_grouped((primals_274, primals_275), ((960, 240, 1, 1), (960, )), ((240, 1, 1, 1), (1, )), 'input')
            buf435 = reinterpret_tensor(buf329, (2, 960), (960, 1), 0); del buf329  # reuse
            buf436 = buf435; del buf435  # reuse
            # Topologically Sorted Source Nodes: [v_13, getitem_26, flatten_27, mul_19, y_26, y_27], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_91.run(buf436, buf434, primals_274, primals_275, 1920, 240, stream=raw_stream0)
            del primals_275
            buf437 = buf430; del buf430  # reuse
            # Topologically Sorted Source Nodes: [input_116, y_27, scale_33, scale_34, input_117], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92.run(buf437, buf436, 94080, stream=raw_stream0)
            assert_size_stride(primals_276, (160, 960, 1, 1), (960, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_118], Original ATen: [aten.convolution]
            buf438 = extern_kernels.convolution(buf437, reinterpret_tensor(primals_276, (160, 960, 1, 1), (960, 1, 960, 960), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf438, (2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_278, primals_279, primals_280, primals_281), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf439 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf442 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf443 = empty_strided_cuda((2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32)
            # Topologically Sorted Source Nodes: [input_119, result_8], Original ATen: [aten._native_batch_norm_legit_functional, aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_add_copy__93.run(buf438, primals_278, primals_279, primals_280, primals_281, buf417, buf439, buf442, primals_278, primals_279, buf443, 160, 98, stream=raw_stream0)
            del primals_278
            del primals_279
            del primals_281
            assert_size_stride(primals_282, (960, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120], Original ATen: [aten.convolution]
            buf444 = extern_kernels.convolution(buf443, reinterpret_tensor(primals_282, (960, 160, 1, 1), (160, 1, 160, 160), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf444, (2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_284, primals_285, primals_286, primals_287), ((960, ), (960, ), (960, ), (960, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf445 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            buf448 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            buf449 = empty_strided_cuda((2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32)
            buf450 = buf449; del buf449  # reuse
            # Topologically Sorted Source Nodes: [input_121, input_122], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__hardswish_87.run(buf450, buf444, primals_284, primals_285, primals_286, primals_287, buf445, buf448, primals_284, primals_285, 960, 98, stream=raw_stream0)
            del primals_284
            del primals_285
            assert_size_stride(primals_288, (960, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123], Original ATen: [aten.convolution]
            buf451 = extern_kernels.convolution(buf450, reinterpret_tensor(primals_288, (960, 1, 5, 5), (25, 1, 5, 1), 0), stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=960, bias=None)
            assert_tensor_metadata(buf451, (2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_290, primals_291), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf452 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            buf455 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 960, 960), torch.float32)
            # Topologically Sorted Source Nodes: [input_124], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__88.run(buf451, primals_290, primals_291, buf452, buf455, primals_290, primals_291, 960, 98, stream=raw_stream0)
            del primals_290
            del primals_291
            assert_size_stride_grouped((primals_292, primals_293), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf456 = empty_strided_cuda((2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32)
            buf457 = reinterpret_tensor(buf328, (2, 960, 1, 1), (960, 1, 1920, 1920), 0); del buf328  # reuse
            buf458 = buf457; del buf457  # reuse
            # Topologically Sorted Source Nodes: [input_124, input_125, scale_35], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_89.run(buf458, buf451, buf452, buf455, primals_292, primals_293, buf456, 1920, 49, stream=raw_stream0)
            assert_size_stride_grouped((primals_294, primals_295), ((240, 960, 1, 1), (240, )), ((960, 1, 1, 1), (1, )), 'input')
            buf459 = empty_strided_cuda((2, 240), (240, 1), torch.float32)
            buf460 = reinterpret_tensor(buf459, (2, 240, 1, 1), (240, 1, 240, 240), 0); del buf459  # reuse
            # Topologically Sorted Source Nodes: [input_125, scale_35, v_14, getitem_28, flatten_29, mul_21, y_28, y_29, scale_36, scale_37], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_hardswish_mean_mul_relu_sum_unsqueeze_view_90.run(buf460, buf458, primals_294, primals_295, 480, 960, stream=raw_stream0)
            del primals_295
            assert_size_stride_grouped((primals_296, primals_297), ((960, 240, 1, 1), (960, )), ((240, 1, 1, 1), (1, )), 'input')
            buf461 = empty_strided_cuda((2, 960), (960, 1), torch.float32)
            buf462 = buf461; del buf461  # reuse
            # Topologically Sorted Source Nodes: [v_15, getitem_30, flatten_31, mul_22, y_30, y_31], Original ATen: [aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_sum_unsqueeze_view_91.run(buf462, buf460, primals_296, primals_297, 1920, 240, stream=raw_stream0)
            del primals_297
            buf463 = buf456; del buf456  # reuse
            # Topologically Sorted Source Nodes: [input_125, y_31, scale_38, scale_39, input_126], Original ATen: [aten.hardswish, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_hardswish_mul_unsqueeze_92.run(buf463, buf462, 94080, stream=raw_stream0)
            assert_size_stride(primals_298, (160, 960, 1, 1), (960, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_127], Original ATen: [aten.convolution]
            buf464 = extern_kernels.convolution(buf463, reinterpret_tensor(primals_298, (160, 960, 1, 1), (960, 1, 960, 960), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf464, (2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_300, primals_301, primals_302, primals_303), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf465 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf468 = empty_strided_cuda((1, 160, 1, 1), (160, 1, 160, 160), torch.float32)
            buf469 = empty_strided_cuda((2, 160, 7, 7), (7840, 1, 1120, 160), torch.float32)
            # Topologically Sorted Source Nodes: [input_128, result_9], Original ATen: [aten._native_batch_norm_legit_functional, aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_add_copy__93.run(buf464, primals_300, primals_301, primals_302, primals_303, buf443, buf465, buf468, primals_300, primals_301, buf469, 160, 98, stream=raw_stream0)
            del primals_300
            del primals_301
            del primals_303
            assert_size_stride(primals_304, (960, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129], Original ATen: [aten.convolution]
            buf470 = extern_kernels.convolution(buf469, reinterpret_tensor(primals_304, (960, 160, 1, 1), (160, 1, 160, 160), 0), stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf470, (2, 960, 7, 7), (47040, 1, 6720, 960), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((primals_306, primals_307), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf471 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 1, 1), torch.float32)
            buf474 = empty_strided_cuda((1, 960, 1, 1), (960, 1, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_130], Original ATen: [aten._native_batch_norm_legit_functional, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_functional_copy__88.run(buf470, primals_306, primals_307, buf471, buf474, primals_306, primals_307, 960, 98, stream=raw_stream0)
            del primals_306
            del primals_307
            assert_size_stride_grouped((primals_308, primals_309), ((960, ), (960, )), ((1, ), (1, )), 'input')
            buf476 = empty_strided_cuda((2, 960, 1, 1), (960, 1, 1920, 1920), torch.float32)
            buf477 = buf476; del buf476  # reuse
            # Topologically Sorted Source Nodes: [input_130, input_131, x], Original ATen: [aten._native_batch_norm_legit_functional, aten.hardswish, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_functional_hardswish_mean_94.run(buf477, buf470, buf471, buf474, primals_308, primals_309, 1920, 49, stream=raw_stream0)
            assert_size_stride_grouped((primals_311, primals_310), ((1280, ), (1280, 960)), ((1, ), (960, 1)), 'input')
            buf478 = empty_strided_cuda((2, 1280), (1280, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_131, x, x_1, input_132], Original ATen: [aten.hardswish, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_311, reinterpret_tensor(buf477, (2, 960), (960, 1), 0), reinterpret_tensor(primals_310, (960, 1280), (1, 960), 0), alpha=1, beta=1, out=buf478)
            del primals_311
            buf479 = empty_strided_cuda((1, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [input_134], Original ATen: [aten.bernoulli]
            aten.randint.low_out(-9223372036854775808, 9223372036854775807, [1], out=buf479)
            buf481 = empty_strided_cuda((2, 1280), (1280, 1), torch.bool)
            buf482 = empty_strided_cuda((2, 1280), (1280, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_133, input_134], Original ATen: [aten.hardswish, aten.bernoulli, aten._to_copy, aten.div, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_bernoulli_div_hardswish_mul_95.run(buf479, buf478, buf481, buf482, 0, 2560, stream=raw_stream0)
            del buf479
            assert_size_stride_grouped((primals_313, primals_312), ((1000, ), (1000, 1280)), ((1, ), (1280, 1)), 'input')
            buf483 = empty_strided_cuda((2, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_135], Original ATen: [aten.t, aten.addmm]
            extern_kernels.addmm(primals_313, buf482, reinterpret_tensor(primals_312, (1280, 1000), (1, 1280), 0), alpha=1, beta=1, out=buf483)
            del primals_313
            assert_size_stride(primals_3, (), (), 'input')
            # Topologically Sorted Source Nodes: [add_], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_3, primals_3, 1, stream=raw_stream0)
            del primals_3
            assert_size_stride(primals_9, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__1], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_9, primals_9, 1, stream=raw_stream0)
            del primals_9
            assert_size_stride(primals_15, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__2], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_15, primals_15, 1, stream=raw_stream0)
            del primals_15
            assert_size_stride(primals_21, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__3], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_21, primals_21, 1, stream=raw_stream0)
            del primals_21
            assert_size_stride(primals_27, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__4], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_27, primals_27, 1, stream=raw_stream0)
            del primals_27
            assert_size_stride(primals_33, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__5], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_33, primals_33, 1, stream=raw_stream0)
            del primals_33
            assert_size_stride(primals_39, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__6], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_39, primals_39, 1, stream=raw_stream0)
            del primals_39
            assert_size_stride(primals_45, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__7], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_45, primals_45, 1, stream=raw_stream0)
            del primals_45
            assert_size_stride(primals_51, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__8], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_51, primals_51, 1, stream=raw_stream0)
            del primals_51
            assert_size_stride(primals_57, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__9], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_57, primals_57, 1, stream=raw_stream0)
            del primals_57
            assert_size_stride(primals_63, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__10], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_63, primals_63, 1, stream=raw_stream0)
            del primals_63
            assert_size_stride(primals_73, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__11], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_73, primals_73, 1, stream=raw_stream0)
            del primals_73
            assert_size_stride(primals_79, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__12], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_79, primals_79, 1, stream=raw_stream0)
            del primals_79
            assert_size_stride(primals_85, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__13], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_85, primals_85, 1, stream=raw_stream0)
            del primals_85
            assert_size_stride(primals_95, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__14], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_95, primals_95, 1, stream=raw_stream0)
            del primals_95
            assert_size_stride(primals_101, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__15], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_101, primals_101, 1, stream=raw_stream0)
            del primals_101
            assert_size_stride(primals_107, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__16], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_107, primals_107, 1, stream=raw_stream0)
            del primals_107
            assert_size_stride(primals_117, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__17], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_117, primals_117, 1, stream=raw_stream0)
            del primals_117
            assert_size_stride(primals_123, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__18], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_123, primals_123, 1, stream=raw_stream0)
            del primals_123
            assert_size_stride(primals_129, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__19], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_129, primals_129, 1, stream=raw_stream0)
            del primals_129
            assert_size_stride(primals_135, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__20], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_135, primals_135, 1, stream=raw_stream0)
            del primals_135
            assert_size_stride(primals_141, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__21], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_141, primals_141, 1, stream=raw_stream0)
            del primals_141
            assert_size_stride(primals_147, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__22], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_147, primals_147, 1, stream=raw_stream0)
            del primals_147
            assert_size_stride(primals_153, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__23], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_153, primals_153, 1, stream=raw_stream0)
            del primals_153
            assert_size_stride(primals_159, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__24], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_159, primals_159, 1, stream=raw_stream0)
            del primals_159
            assert_size_stride(primals_165, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__25], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_165, primals_165, 1, stream=raw_stream0)
            del primals_165
            assert_size_stride(primals_171, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__26], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_171, primals_171, 1, stream=raw_stream0)
            del primals_171
            assert_size_stride(primals_177, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__27], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_177, primals_177, 1, stream=raw_stream0)
            del primals_177
            assert_size_stride(primals_183, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__28], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_183, primals_183, 1, stream=raw_stream0)
            del primals_183
            assert_size_stride(primals_189, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__29], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_189, primals_189, 1, stream=raw_stream0)
            del primals_189
            assert_size_stride(primals_195, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__30], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_195, primals_195, 1, stream=raw_stream0)
            del primals_195
            assert_size_stride(primals_201, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__31], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_201, primals_201, 1, stream=raw_stream0)
            del primals_201
            assert_size_stride(primals_211, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__32], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_211, primals_211, 1, stream=raw_stream0)
            del primals_211
            assert_size_stride(primals_217, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__33], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_217, primals_217, 1, stream=raw_stream0)
            del primals_217
            assert_size_stride(primals_223, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__34], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_223, primals_223, 1, stream=raw_stream0)
            del primals_223
            assert_size_stride(primals_233, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__35], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_233, primals_233, 1, stream=raw_stream0)
            del primals_233
            assert_size_stride(primals_239, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__36], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_239, primals_239, 1, stream=raw_stream0)
            del primals_239
            assert_size_stride(primals_245, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__37], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_245, primals_245, 1, stream=raw_stream0)
            del primals_245
            assert_size_stride(primals_255, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__38], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_255, primals_255, 1, stream=raw_stream0)
            del primals_255
            assert_size_stride(primals_261, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__39], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_261, primals_261, 1, stream=raw_stream0)
            del primals_261
            assert_size_stride(primals_267, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__40], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_267, primals_267, 1, stream=raw_stream0)
            del primals_267
            assert_size_stride(primals_277, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__41], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_277, primals_277, 1, stream=raw_stream0)
            del primals_277
            assert_size_stride(primals_283, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__42], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_283, primals_283, 1, stream=raw_stream0)
            del primals_283
            assert_size_stride(primals_289, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__43], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_289, primals_289, 1, stream=raw_stream0)
            del primals_289
            assert_size_stride(primals_299, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__44], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_299, primals_299, 1, stream=raw_stream0)
            del primals_299
            assert_size_stride(primals_305, (), (), 'input')
            # Topologically Sorted Source Nodes: [add__45], Original ATen: [aten.add, aten.copy_]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_copy__96.run(primals_305, primals_305, 1, stream=raw_stream0)
            del primals_305
        return (buf483, buf0, buf1, primals_6, primals_7, primals_8, primals_12, primals_14, primals_18, primals_20, primals_24, primals_26, primals_30, primals_32, primals_36, primals_38, primals_42, primals_44, primals_48, primals_50, primals_54, primals_56, primals_60, primals_62, primals_66, primals_67, primals_68, primals_70, primals_72, primals_76, primals_78, primals_82, primals_84, primals_88, primals_89, primals_90, primals_92, primals_94, primals_98, primals_100, primals_104, primals_106, primals_110, primals_111, primals_112, primals_114, primals_116, primals_120, primals_122, primals_126, primals_127, primals_128, primals_132, primals_133, primals_134, primals_138, primals_140, primals_144, primals_145, primals_146, primals_150, primals_151, primals_152, primals_156, primals_158, primals_162, primals_163, primals_164, primals_168, primals_169, primals_170, primals_174, primals_176, primals_180, primals_181, primals_182, primals_186, primals_187, primals_188, primals_192, primals_194, primals_198, primals_199, primals_200, primals_204, primals_205, primals_206, primals_208, primals_210, primals_214, primals_216, primals_220, primals_221, primals_222, primals_226, primals_227, primals_228, primals_230, primals_232, primals_236, primals_238, primals_242, primals_243, primals_244, primals_248, primals_249, primals_250, primals_252, primals_254, primals_258, primals_260, primals_264, primals_265, primals_266, primals_270, primals_271, primals_272, primals_274, primals_276, primals_280, primals_282, primals_286, primals_287, primals_288, primals_292, primals_293, primals_294, primals_296, primals_298, primals_302, primals_304, primals_308, primals_309, primals_310, primals_312, buf2, buf9, buf12, buf14, buf15, reinterpret_tensor(buf25, (16, ), (1, ), 0), buf26, buf27, reinterpret_tensor(buf37, (16, ), (1, ), 0), buf38, buf39, reinterpret_tensor(buf49, (64, ), (1, ), 0), buf50, buf51, reinterpret_tensor(buf58, (64, ), (1, ), 0), buf59, buf60, reinterpret_tensor(buf67, (24, ), (1, ), 0), buf68, buf69, reinterpret_tensor(buf76, (72, ), (1, ), 0), buf77, buf78, reinterpret_tensor(buf85, (72, ), (1, ), 0), buf86, buf87, reinterpret_tensor(buf94, (24, ), (1, ), 0), buf95, buf96, reinterpret_tensor(buf103, (72, ), (1, ), 0), buf104, buf105, buf109, buf112, reinterpret_tensor(buf116, (2, 1, 72), (72, 72, 1), 0), buf118, reinterpret_tensor(buf120, (2, 72, 1, 1), (72, 1, 1, 1), 0), buf121, buf122, reinterpret_tensor(buf129, (40, ), (1, ), 0), buf130, buf131, reinterpret_tensor(buf138, (120, ), (1, ), 0), buf139, buf140, buf144, buf147, reinterpret_tensor(buf151, (2, 1, 120), (120, 120, 1), 0), buf153, reinterpret_tensor(buf155, (2, 120, 1, 1), (120, 1, 1, 1), 0), buf156, buf157, reinterpret_tensor(buf164, (40, ), (1, ), 0), buf165, buf166, reinterpret_tensor(buf173, (120, ), (1, ), 0), buf174, buf175, buf179, buf182, reinterpret_tensor(buf186, (2, 1, 120), (120, 120, 1), 0), buf188, reinterpret_tensor(buf190, (2, 120, 1, 1), (120, 1, 1, 1), 0), buf191, buf192, reinterpret_tensor(buf199, (40, ), (1, ), 0), buf200, buf201, buf205, buf208, buf210, buf211, buf215, buf218, buf220, buf221, reinterpret_tensor(buf228, (80, ), (1, ), 0), buf229, buf230, buf234, buf237, buf239, buf240, buf244, buf247, buf249, buf250, reinterpret_tensor(buf257, (80, ), (1, ), 0), buf258, buf259, buf263, buf266, buf268, buf269, buf273, buf276, buf278, buf279, reinterpret_tensor(buf286, (80, ), (1, ), 0), buf287, buf288, buf292, buf295, buf297, buf298, buf302, buf305, buf307, buf308, reinterpret_tensor(buf315, (80, ), (1, ), 0), buf316, buf317, buf321, buf324, buf326, buf327, buf331, buf334, reinterpret_tensor(buf338, (2, 1, 480), (480, 480, 1), 0), buf340, reinterpret_tensor(buf342, (2, 480, 1, 1), (480, 1, 1, 1), 0), buf343, buf344, reinterpret_tensor(buf351, (112, ), (1, ), 0), buf352, buf353, buf357, buf360, buf362, buf363, buf367, buf370, reinterpret_tensor(buf374, (2, 1, 672), (672, 672, 1), 0), buf376, reinterpret_tensor(buf378, (2, 672, 1, 1), (672, 1, 1, 1), 0), buf379, buf380, reinterpret_tensor(buf387, (112, ), (1, ), 0), buf388, buf389, buf393, buf396, buf398, buf399, buf400, buf403, reinterpret_tensor(buf406, (2, 1, 672), (672, 672, 1), 0), buf408, reinterpret_tensor(buf410, (2, 672, 1, 1), (672, 1, 1, 1), 0), buf411, buf412, reinterpret_tensor(buf416, (160, ), (1, ), 0), buf417, buf418, buf419, buf422, buf424, buf425, buf426, buf429, reinterpret_tensor(buf432, (2, 1, 960), (960, 960, 1), 0), buf434, reinterpret_tensor(buf436, (2, 960, 1, 1), (960, 1, 1, 1), 0), buf437, buf438, reinterpret_tensor(buf442, (160, ), (1, ), 0), buf443, buf444, buf445, buf448, buf450, buf451, buf452, buf455, reinterpret_tensor(buf458, (2, 1, 960), (960, 960, 1), 0), buf460, reinterpret_tensor(buf462, (2, 960, 1, 1), (960, 1, 1, 1), 0), buf463, buf464, reinterpret_tensor(buf468, (160, ), (1, ), 0), buf469, buf470, buf471, buf474, reinterpret_tensor(buf477, (2, 960), (960, 1), 0), buf478, buf481, buf482, reinterpret_tensor(buf465, (1, 160, 1, 1), (160, 1, 1, 1), 0), reinterpret_tensor(buf439, (1, 160, 1, 1), (160, 1, 1, 1), 0), reinterpret_tensor(buf413, (1, 160, 1, 1), (160, 1, 1, 1), 0), reinterpret_tensor(buf384, (1, 112, 1, 1), (112, 1, 1, 1), 0), reinterpret_tensor(buf348, (1, 112, 1, 1), (112, 1, 1, 1), 0), reinterpret_tensor(buf312, (1, 80, 1, 1), (80, 1, 1, 1), 0), reinterpret_tensor(buf283, (1, 80, 1, 1), (80, 1, 1, 1), 0), reinterpret_tensor(buf254, (1, 80, 1, 1), (80, 1, 1, 1), 0), reinterpret_tensor(buf225, (1, 80, 1, 1), (80, 1, 1, 1), 0), reinterpret_tensor(buf196, (1, 40, 1, 1), (40, 1, 1, 1), 0), reinterpret_tensor(buf170, (1, 120, 1, 1), (120, 1, 1, 1), 0), reinterpret_tensor(buf161, (1, 40, 1, 1), (40, 1, 1, 1), 0), reinterpret_tensor(buf135, (1, 120, 1, 1), (120, 1, 1, 1), 0), reinterpret_tensor(buf126, (1, 40, 1, 1), (40, 1, 1, 1), 0), reinterpret_tensor(buf100, (1, 72, 1, 1), (72, 1, 1, 1), 0), reinterpret_tensor(buf91, (1, 24, 1, 1), (24, 1, 1, 1), 0), reinterpret_tensor(buf82, (1, 72, 1, 1), (72, 1, 1, 1), 0), reinterpret_tensor(buf73, (1, 72, 1, 1), (72, 1, 1, 1), 0), reinterpret_tensor(buf64, (1, 24, 1, 1), (24, 1, 1, 1), 0), reinterpret_tensor(buf55, (1, 64, 1, 1), (64, 1, 1, 1), 0), reinterpret_tensor(buf46, (1, 64, 1, 1), (64, 1, 1, 1), 0), reinterpret_tensor(buf34, (1, 16, 1, 1), (16, 1, 1, 1), 0), reinterpret_tensor(buf22, (1, 16, 1, 1), (16, 1, 1, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((16, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_2 = rand_strided((2, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    primals_3 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_4 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((16, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_10 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_12 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((16, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_16 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_19 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_20 = rand_strided((64, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_21 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_22 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_23 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_24 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_25 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_26 = rand_strided((64, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_27 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_28 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_29 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_30 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_31 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_32 = rand_strided((24, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_33 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_34 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_35 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_36 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_37 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_38 = rand_strided((72, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_39 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_40 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_41 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_42 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_43 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_44 = rand_strided((72, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_45 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_46 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_47 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_48 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_49 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_50 = rand_strided((24, 72, 1, 1), (72, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_51 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_52 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_53 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_54 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_55 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_56 = rand_strided((72, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_57 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_58 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_59 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_60 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_61 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_62 = rand_strided((72, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_63 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_64 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_65 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_66 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_67 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_68 = rand_strided((24, 72, 1, 1), (72, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_69 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_70 = rand_strided((72, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_71 = rand_strided((72, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_72 = rand_strided((40, 72, 1, 1), (72, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_73 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_74 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_75 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_76 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_77 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_78 = rand_strided((120, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_79 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_80 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_81 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_82 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_83 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_84 = rand_strided((120, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_85 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_86 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_87 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_88 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_89 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_90 = rand_strided((32, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_91 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_92 = rand_strided((120, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_93 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_94 = rand_strided((40, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_95 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_96 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_97 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_98 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_99 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_100 = rand_strided((120, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_101 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_102 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_103 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_104 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_105 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_106 = rand_strided((120, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_107 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_108 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_109 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_110 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_111 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_112 = rand_strided((32, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_113 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_114 = rand_strided((120, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_115 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_116 = rand_strided((40, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_117 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_118 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_119 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_120 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_121 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_122 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_123 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_124 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_125 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_126 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_127 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_128 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_129 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_130 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_131 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_132 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_133 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_134 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_135 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_136 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_137 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_138 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_139 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_140 = rand_strided((200, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_141 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_142 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_143 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_144 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_145 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_146 = rand_strided((200, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_147 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_148 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_149 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_150 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_151 = rand_strided((200, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_152 = rand_strided((80, 200, 1, 1), (200, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_153 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_154 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_155 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_156 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_157 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_158 = rand_strided((184, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_159 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_160 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_161 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_162 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_163 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_164 = rand_strided((184, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_165 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_166 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_167 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_168 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_169 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_170 = rand_strided((80, 184, 1, 1), (184, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_171 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_172 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_173 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_174 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_175 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_176 = rand_strided((184, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_177 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_178 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_179 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_180 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_181 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_182 = rand_strided((184, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_183 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_184 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_185 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_186 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_187 = rand_strided((184, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_188 = rand_strided((80, 184, 1, 1), (184, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_189 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_190 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_191 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_192 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_193 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_194 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_195 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_196 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_197 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_198 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_199 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_200 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_201 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_202 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_203 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_204 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_205 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_206 = rand_strided((120, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_207 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_208 = rand_strided((480, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_209 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_210 = rand_strided((112, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_211 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_212 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_213 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_214 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_215 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_216 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_217 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_218 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_219 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_220 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_221 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_222 = rand_strided((672, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    primals_223 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_224 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_225 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_226 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_227 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_228 = rand_strided((168, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_229 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_230 = rand_strided((672, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_231 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_232 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_233 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_234 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_235 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_236 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_237 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_238 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_239 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_240 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_241 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_242 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_243 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_244 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_245 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_246 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_247 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_248 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_249 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_250 = rand_strided((168, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_251 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_252 = rand_strided((672, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_253 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_254 = rand_strided((160, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_255 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_256 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_257 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_258 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_259 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_260 = rand_strided((960, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_261 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_262 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_263 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_264 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_265 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_266 = rand_strided((960, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_267 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_268 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_269 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_270 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_271 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_272 = rand_strided((240, 960, 1, 1), (960, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_273 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_274 = rand_strided((960, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_275 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_276 = rand_strided((160, 960, 1, 1), (960, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_277 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_278 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_279 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_280 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_281 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_282 = rand_strided((960, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_283 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_284 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_285 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_286 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_287 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_288 = rand_strided((960, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    primals_289 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_290 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_291 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_292 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_293 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_294 = rand_strided((240, 960, 1, 1), (960, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_295 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_296 = rand_strided((960, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_297 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_298 = rand_strided((160, 960, 1, 1), (960, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_299 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_300 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_301 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_302 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_303 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_304 = rand_strided((960, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    primals_305 = rand_strided((), (), device='cuda:0', dtype=torch.int64)
    primals_306 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_307 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_308 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_309 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_310 = rand_strided((1280, 960), (960, 1), device='cuda:0', dtype=torch.float32)
    primals_311 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_312 = rand_strided((1000, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    primals_313 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42, primals_43, primals_44, primals_45, primals_46, primals_47, primals_48, primals_49, primals_50, primals_51, primals_52, primals_53, primals_54, primals_55, primals_56, primals_57, primals_58, primals_59, primals_60, primals_61, primals_62, primals_63, primals_64, primals_65, primals_66, primals_67, primals_68, primals_69, primals_70, primals_71, primals_72, primals_73, primals_74, primals_75, primals_76, primals_77, primals_78, primals_79, primals_80, primals_81, primals_82, primals_83, primals_84, primals_85, primals_86, primals_87, primals_88, primals_89, primals_90, primals_91, primals_92, primals_93, primals_94, primals_95, primals_96, primals_97, primals_98, primals_99, primals_100, primals_101, primals_102, primals_103, primals_104, primals_105, primals_106, primals_107, primals_108, primals_109, primals_110, primals_111, primals_112, primals_113, primals_114, primals_115, primals_116, primals_117, primals_118, primals_119, primals_120, primals_121, primals_122, primals_123, primals_124, primals_125, primals_126, primals_127, primals_128, primals_129, primals_130, primals_131, primals_132, primals_133, primals_134, primals_135, primals_136, primals_137, primals_138, primals_139, primals_140, primals_141, primals_142, primals_143, primals_144, primals_145, primals_146, primals_147, primals_148, primals_149, primals_150, primals_151, primals_152, primals_153, primals_154, primals_155, primals_156, primals_157, primals_158, primals_159, primals_160, primals_161, primals_162, primals_163, primals_164, primals_165, primals_166, primals_167, primals_168, primals_169, primals_170, primals_171, primals_172, primals_173, primals_174, primals_175, primals_176, primals_177, primals_178, primals_179, primals_180, primals_181, primals_182, primals_183, primals_184, primals_185, primals_186, primals_187, primals_188, primals_189, primals_190, primals_191, primals_192, primals_193, primals_194, primals_195, primals_196, primals_197, primals_198, primals_199, primals_200, primals_201, primals_202, primals_203, primals_204, primals_205, primals_206, primals_207, primals_208, primals_209, primals_210, primals_211, primals_212, primals_213, primals_214, primals_215, primals_216, primals_217, primals_218, primals_219, primals_220, primals_221, primals_222, primals_223, primals_224, primals_225, primals_226, primals_227, primals_228, primals_229, primals_230, primals_231, primals_232, primals_233, primals_234, primals_235, primals_236, primals_237, primals_238, primals_239, primals_240, primals_241, primals_242, primals_243, primals_244, primals_245, primals_246, primals_247, primals_248, primals_249, primals_250, primals_251, primals_252, primals_253, primals_254, primals_255, primals_256, primals_257, primals_258, primals_259, primals_260, primals_261, primals_262, primals_263, primals_264, primals_265, primals_266, primals_267, primals_268, primals_269, primals_270, primals_271, primals_272, primals_273, primals_274, primals_275, primals_276, primals_277, primals_278, primals_279, primals_280, primals_281, primals_282, primals_283, primals_284, primals_285, primals_286, primals_287, primals_288, primals_289, primals_290, primals_291, primals_292, primals_293, primals_294, primals_295, primals_296, primals_297, primals_298, primals_299, primals_300, primals_301, primals_302, primals_303, primals_304, primals_305, primals_306, primals_307, primals_308, primals_309, primals_310, primals_311, primals_312, primals_313]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

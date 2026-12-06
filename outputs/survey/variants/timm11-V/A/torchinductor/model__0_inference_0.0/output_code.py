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


# kernel path: /workspace/work/survey/cache/zu/czu752hulptm76ntnlrvs7vywpoaj42meau6sr645h3kx2oblpfj.py
# Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   flatten => view
#   layer_norm => clone, var_mean
#   x => convolution
#   x_1 => permute
#   x_2 => add
# Graph fragment:
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %add : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute, %arg3_1), kwargs = {})
#   %clone : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf1,%buf2,%buf3
triton_red_fused_add_convolution_native_layer_norm_transpose_view_0 = async_compile.triton('triton_red_fused_add_convolution_native_layer_norm_transpose_view_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'y': 256, 'x': 2, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_red_fused_add_convolution_native_layer_norm_transpose_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'y': 150528, 'x': 2352, 'r0_': 151296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_convolution_native_layer_norm_transpose_view_0(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 2
    r0_numel = 96
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, None, :]
    rbase = r0_base
    x1 = xindex
    y0 = yindex
    tmp6_mean = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (y0 + 196*r0_2 + 18816*x1), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2 + 96*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr2 + (r0_2 + 96*x1 + 192*y0), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [YBLOCK, XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask & xmask & ymask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask & ymask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask & ymask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 2)
    tmp6 = tmp7[:, :, None]
    tmp10 = tmp8[:, :, None]
    tmp11 = tmp9[:, :, None]
    tl.store(out_ptr0 + (x1 + 2*y0), tmp6, xmask & ymask)
    tl.store(out_ptr1 + (x1 + 2*y0), tmp10, xmask & ymask)
    tl.store(out_ptr2 + (x1 + 2*y0), tmp11, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jc/cjcqtgnvlnk2efzzsaj2rn7k5cruiaqmteiy4b3w7evqhpgnh4w6.py
# Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   flatten => view
#   layer_norm => clone, var_mean
#   x => convolution
#   x_1 => permute
#   x_2 => add
# Graph fragment:
#   %buf1 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf1]
#   %buf2 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf2]
#   %buf3 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf3]
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %add : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute, %arg3_1), kwargs = {})
#   %clone : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_1,%buf5
triton_per_fused_add_convolution_native_layer_norm_transpose_view_1 = async_compile.triton('triton_per_fused_add_convolution_native_layer_norm_transpose_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_native_layer_norm_transpose_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 3136, 'r0_': 1176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_native_layer_norm_transpose_view_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 2*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 2*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 2*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sd/csde2w64btlqvujv34hrd6vxerbnfrhbehup2s34glxlwsgvpzov.py
# Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   flatten => view
#   layer_norm => add_1, add_2, clone, mul, mul_1, rsqrt, sub, var_mean
#   x => convolution
#   x_1 => permute
#   x_2 => add
# Graph fragment:
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %getitem_1 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf5 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf5]
#   %arg5_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %add : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute, %arg3_1), kwargs = {})
#   %clone : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_1,), kwargs = {})
#   %mul : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg5_1), kwargs = {})
#   %add_2 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg6_1), kwargs = {})
#   return %add_2
triton_poi_fused_add_convolution_native_layer_norm_transpose_view_2 = async_compile.triton('triton_poi_fused_add_convolution_native_layer_norm_transpose_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_native_layer_norm_transpose_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 150528, 'x': 455456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_native_layer_norm_transpose_view_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 192
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 196*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1 + 192*y0), xmask & ymask)
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 - tmp5
    tmp8 = tl.full([1, 1], 192.0, tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.full([1, 1], 1e-06, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tmp6 * tmp12
    tmp15 = tmp13 * tmp14
    tmp17 = tmp15 + tmp16
    tl.store(out_ptr0 + (x1 + 192*y0), tmp17, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/js/cjsqgpz4pbx6czb4so464dejs3eeecjnizqmpl65h6df34rjsr44.py
# Topologically Sorted Source Nodes: [linear, reshape, qkv, getitem, q], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
# Source node to ATen node mapping:
#   getitem => select
#   linear => view_2
#   q => mul_2
#   qkv => permute_2
#   reshape => view_3
# Graph fragment:
#   %addmm : Tensor "f32[196, 576][576, 1]cuda:0" = PlaceHolder[target=addmm]
#   %view_2 : Tensor "f32[1, 196, 576][112896, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [1, 196, 576]), kwargs = {})
#   %view_3 : Tensor "f32[1, 196, 3, 4, 48][112896, 576, 192, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [1, 196, 3, 4, 48]), kwargs = {})
#   %permute_2 : Tensor "f32[3, 1, 4, 196, 48][192, 112896, 48, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [2, 0, 3, 1, 4]), kwargs = {})
#   %select : Tensor "f32[1, 4, 196, 48][112896, 48, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_2, 0, 0), kwargs = {})
#   %mul_2 : Tensor "f32[1, 4, 196, 48][37632, 48, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, 0.14433756729740643), kwargs = {})
#   return %expand
triton_poi_fused__unsafe_view_mul_permute_select_view_3 = async_compile.triton('triton_poi_fused__unsafe_view_mul_permute_select_view_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_mul_permute_select_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 451584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_permute_select_view_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 48)
    x1 = ((xindex // 48) % 196)
    x2 = xindex // 9408
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 48*x2 + 576*x1), xmask)
    tmp1 = tl.full([1], 0.14433756729740643, tl.float32)
    tmp2 = tmp0 * tmp1
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mq/cmqsb2eonezpfgrgj6sk6ffyfau43i662qnfqas3kovmnn42bjex.py
# Topologically Sorted Source Nodes: [attn, permute_1, linear_1], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   attn => view_6
#   linear_1 => add_3, mm, permute_5, view_7, view_8
#   permute_1 => permute_4
# Graph fragment:
#   %bmm : Tensor "f32[4, 196, 196][38416, 196, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg9_1 : Tensor "f32[4, 4][4, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %view_6 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 4, 196, 196]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 196, 196, 4][153664, 196, 1, 38416]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 3, 1]), kwargs = {})
#   %view_7 : Tensor "f32[38416, 4][1, 38416]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_4, [38416, 4]), kwargs = {})
#   %permute_5 : Tensor "f32[4, 4][1, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%arg9_1, [1, 0]), kwargs = {})
#   %mm : Tensor "f32[38416, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_7, %permute_5), kwargs = {})
#   %view_8 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 196, 196, 4]), kwargs = {})
#   %add_3 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_8, %arg10_1), kwargs = {})
#   return %add_3
triton_poi_fused__unsafe_view_add_mm_permute_t_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_mm_permute_t_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_mm_permute_t_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1843984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_mm_permute_t_view_4(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 153664
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (4*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (38416 + x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (1 + 4*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (76832 + x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (2 + 4*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (115248 + x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (3 + 4*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tmp16 = tmp14 + tmp15
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gu/cgua3bq56aqtg6qwijsv4fxjjxcjvpy5mzc7hsgguzei2lvzbpv5.py
# Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   attn_1 => permute_6
#   attn_2 => clone_1
# Graph fragment:
#   %add_3 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0" = PlaceHolder[target=add_3]
#   %permute_6 : Tensor "f32[1, 4, 196, 196][153664, 1, 784, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %prepare_softmax_online_default_23 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%clone_1, -1), kwargs = {})
#   return %buf12,%buf13
triton_red_fused__softmax_permute_prepare_softmax_online_5 = async_compile.triton('triton_red_fused__softmax_permute_prepare_softmax_online_5', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__softmax_permute_prepare_softmax_online_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 639744, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__softmax_permute_prepare_softmax_online_5(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1568
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 4)
    x1 = xindex // 4
    _tmp4_max = tl.full([XBLOCK, R0_BLOCK], float('-inf'), tl.float32)
    _tmp4_sum = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 4*r0_2 + 392*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 1.0, tl.float32)
        tmp2 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])

        _tmp4_max_next, _tmp4_sum_next = triton_helpers.online_softmax_combine_with_sum(
            _tmp4_max, _tmp4_sum, tmp2, tmp3,
            False, False
        )

        _tmp4_max = tl.where(r0_mask & xmask, _tmp4_max_next, _tmp4_max)
        _tmp4_sum = tl.where(r0_mask & xmask, _tmp4_sum_next, _tmp4_sum)

    tmp4, tmp5 = triton_helpers.online_softmax_reduce(
        _tmp4_max, _tmp4_sum, 1,
        False, False)
    tmp4 = tmp4[:, None]
    tmp5 = tmp5[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
    tl.store(out_ptr1 + (x3), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/km/ckm56bef4ilya72gmlxs4n63xtthri66ke3urhjgc5ynmvgjm5vd.py
# Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   attn_1 => permute_6
#   attn_2 => clone_1
# Graph fragment:
#   %buf12 : Tensor "f32[1, 4, 196, 1, 2][1568, 1, 8, 1568, 4]cuda:0" = PlaceHolder[target=buf12]
#   %buf13 : Tensor "f32[1, 4, 196, 1, 2][1568, 1, 8, 1568, 4]cuda:0" = PlaceHolder[target=buf13]
#   %permute_6 : Tensor "f32[1, 4, 196, 196][153664, 1, 784, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %prepare_softmax_online_default_23 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%clone_1, -1), kwargs = {})
#   return %getitem_160,%getitem_161
triton_per_fused__softmax_permute_prepare_softmax_online_6 = async_compile.triton('triton_per_fused__softmax_permute_prepare_softmax_online_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'y': 256, 'x': 4, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_per_fused__softmax_permute_prepare_softmax_online_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'y': 12544, 'x': 6272, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_permute_prepare_softmax_online_6(in_ptr0, in_ptr1, out_ptr0, out_ptr1, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 4
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 4*r0_2 + 8*y0), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x1 + 4*r0_2 + 8*y0), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.broadcast_to(tmp0, [YBLOCK, XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [YBLOCK, XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask & ymask, tmp2, float("-inf"))
    tmp6 = tl.where(r0_mask & xmask & ymask, tmp3, 0)

    tmp4, tmp7 = triton_helpers.online_softmax_reduce(
        tmp5, tmp6, 2,
        False, False)
    tmp4 = tmp4[:, :, None]
    tmp7 = tmp7[:, :, None]
    tl.store(out_ptr0 + (y0 + 196*x1), tmp4, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 196*x1), tmp7, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dc/cdcoqfzjehfnmn5ma4vhgdg3zzji2umsv36gxgrjpc33w6p6enzi.py
# Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax]
# Source node to ATen node mapping:
#   attn_1 => permute_6
#   attn_2 => clone_1, div, exp_default_23, sub_tensor_23
# Graph fragment:
#   %add_3 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0" = PlaceHolder[target=add_3]
#   %getitem_160 : Tensor "f32[1, 4, 196, 1][784, 196, 1, 784]cuda:0" = PlaceHolder[target=getitem_160]
#   %getitem_161 : Tensor "f32[1, 4, 196, 1][784, 196, 1, 784]cuda:0" = PlaceHolder[target=getitem_161]
#   %permute_6 : Tensor "f32[1, 4, 196, 196][153664, 1, 784, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %sub_tensor_23 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_1, %getitem_160), kwargs = {})
#   %exp_default_23 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_23,), kwargs = {})
#   %div : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_23, %getitem_161), kwargs = {})
#   return %div
triton_poi_fused__softmax_permute_7 = async_compile.triton('triton_poi_fused__softmax_permute_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 65536}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__softmax_permute_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 307328, 'x': 1235584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__softmax_permute_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4
    xnumel = 38416
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x2 = xindex // 196
    tmp0 = tl.load(in_ptr0 + (y0 + 4*x3), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x2 + 196*y0), xmask & ymask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x2 + 196*y0), xmask & ymask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp3 = libdevice.exp(tmp2)
    tmp5 = (tmp3 / tmp4)
    tl.store(out_ptr0 + (x3 + 38432*y0), tmp5, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qt/cqtsktm7ymfvwvu7epmhhxbqpzwjw4oahsuofj4c6ez4rck5f6ry.py
# Topologically Sorted Source Nodes: [attn_1, attn_2, permute_3, linear_2], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   attn_1 => permute_6
#   attn_2 => clone_1, div, exp_default_23, sub_tensor_23
#   linear_2 => add_4, mm_1, permute_8, view_10, view_9
#   permute_3 => permute_7
# Graph fragment:
#   %div : Tensor "f32[1, 4, 196, 196][153728, 38432, 196, 1]cuda:0" = PlaceHolder[target=div]
#   %arg11_1 : Tensor "f32[4, 4][4, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg12_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %permute_6 : Tensor "f32[1, 4, 196, 196][153664, 1, 784, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   %sub_tensor_23 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_1, %getitem_160), kwargs = {})
#   %exp_default_23 : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_23,), kwargs = {})
#   %div : Tensor "f32[1, 4, 196, 196][153664, 38416, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_23, %getitem_161), kwargs = {})
#   %permute_7 : Tensor "f32[1, 196, 196, 4][153664, 196, 1, 38416]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%div, [0, 2, 3, 1]), kwargs = {})
#   %view_9 : Tensor "f32[38416, 4][1, 38416]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_7, [38416, 4]), kwargs = {})
#   %permute_8 : Tensor "f32[4, 4][1, 4]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%arg11_1, [1, 0]), kwargs = {})
#   %mm_1 : Tensor "f32[38416, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mm.default](args = (%view_9, %permute_8), kwargs = {})
#   %view_10 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 196, 196, 4]), kwargs = {})
#   %add_4 : Tensor "f32[1, 196, 196, 4][153664, 784, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_10, %arg12_1), kwargs = {})
#   return %add_4
triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8 = async_compile.triton('triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1843984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 153664
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 4
    x0 = (xindex % 4)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (4*x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (38432 + x1), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (1 + 4*x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr0 + (76864 + x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr1 + (2 + 4*x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr0 + (115296 + x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr1 + (3 + 4*x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp5 = tmp3 * tmp4
    tmp6 = tmp2 + tmp5
    tmp9 = tmp7 * tmp8
    tmp10 = tmp6 + tmp9
    tmp13 = tmp11 * tmp12
    tmp14 = tmp10 + tmp13
    tmp16 = tmp14 + tmp15
    tl.store(out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y3/cy3dekzhnbjpn267gkpgiqnk7s2tg6qz3o5l7qf5jqxe4nto6dt6.py
# Topologically Sorted Source Nodes: [matmul_1, transpose_2, x_4], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_1 => view_13
#   transpose_2 => permute_10
#   x_4 => clone_2
# Graph fragment:
#   %bmm_1 : Tensor "f32[4, 196, 48][9408, 48, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_13 : Tensor "f32[1, 4, 196, 48][37632, 9408, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1, 4, 196, 48]), kwargs = {})
#   %permute_10 : Tensor "f32[1, 196, 4, 48][37632, 48, 9408, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_13, [0, 2, 1, 3]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 196, 4, 48][37632, 192, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused_clone_transpose_view_9 = async_compile.triton('triton_poi_fused_clone_transpose_view_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 451584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 48)
    x1 = ((xindex // 48) % 4)
    x2 = xindex // 192
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 48*x2 + 9408*x1), xmask)
    tl.store(out_ptr0 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zy/czyny7cqfkj2juelgnregvtcfhcldcrlxu3qglaawhbzphplmzby.py
# Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, x_5, mul_1, x_7, layer_norm_1], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.addmm, aten._unsafe_view, aten.mul, aten.native_layer_norm]
# Source node to ATen node mapping:
#   flatten => view
#   layer_norm_1 => add_6, add_7, clone_3, mul_4, mul_5, rsqrt_1, sub_2, var_mean_1
#   mul_1 => mul_3
#   x => convolution
#   x_1 => permute
#   x_2 => add
#   x_5 => add_tensor_77, view_16
#   x_7 => add_5
# Graph fragment:
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg14_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %mm_default_77 : Tensor "f32[196, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_77]
#   %add_5 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=add_5]
#   %getitem_3 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf23 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf23]
#   %arg16_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %add : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute, %arg3_1), kwargs = {})
#   %add_tensor_77 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, %mm_default_77), kwargs = {})
#   %view_16 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_77, [1, 196, 192]), kwargs = {})
#   %mul_3 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg4_1, %view_16), kwargs = {})
#   %add_5 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %mul_3), kwargs = {})
#   %clone_3 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_5,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_3, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_3, %getitem_3), kwargs = {})
#   %add_6 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_4 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %arg16_1), kwargs = {})
#   %add_7 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %arg17_1), kwargs = {})
#   return %add_5,%getitem_3,%buf23,%add_7
triton_red_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_transpose_view_10 = async_compile.triton('triton_red_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_transpose_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_transpose_view_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 150528, 'r0_': 907008}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_transpose_view_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp12_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp12_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp12_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 196*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr2 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp7 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp4 = tmp2 + tmp3
        tmp8 = tmp6 + tmp7
        tmp9 = tmp5 * tmp8
        tmp10 = tmp4 + tmp9
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp12_mean_next, tmp12_m2_next, tmp12_weight_next = triton_helpers.welford_reduce(
            tmp11, tmp12_mean, tmp12_m2, tmp12_weight, roffset == 0
        )
        tmp12_mean = tl.where(r0_mask & xmask, tmp12_mean_next, tmp12_mean)
        tmp12_m2 = tl.where(r0_mask & xmask, tmp12_m2_next, tmp12_m2)
        tmp12_weight = tl.where(r0_mask & xmask, tmp12_weight_next, tmp12_weight)
        tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp10, r0_mask & xmask)
    tmp13, tmp14, tmp15 = triton_helpers.welford(tmp12_mean, tmp12_m2, tmp12_weight, 1)
    tmp12 = tmp13[:, None]
    tmp16 = tmp14[:, None]
    tmp17 = tmp15[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.debug_barrier()
        tmp18 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp28 = tl.load(in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp19 = tmp18 - tmp12
        tmp20 = tl.full([1, 1], 192.0, tl.float32)
        tmp21 = (tmp16 / tmp20)
        tmp22 = tl.full([1, 1], 1e-06, tl.float32)
        tmp23 = tmp21 + tmp22
        tmp24 = libdevice.rsqrt(tmp23)
        tmp25 = tmp19 * tmp24
        tmp27 = tmp25 * tmp26
        tmp29 = tmp27 + tmp28
        tl.store(out_ptr2 + (r0_1 + 192*x0), tmp29, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wn/cwnqgzohhyetrzkdpjc4luqbleesjw7kwwbu5uj7wv735r52sxvd.py
# Topologically Sorted Source Nodes: [x_8, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_8 => add_tensor_76, view_18
#   x_9 => add_8, erf, mul_6, mul_7, mul_8
# Graph fragment:
#   %arg19_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %mm_default_76 : Tensor "f32[196, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_76]
#   %add_tensor_76 : Tensor "f32[196, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg19_1, %mm_default_76), kwargs = {})
#   %view_18 : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_76, [1, 196, 768]), kwargs = {})
#   %mul_6 : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_18, 0.5), kwargs = {})
#   %mul_7 : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_18, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_7,), kwargs = {})
#   %add_8 : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 196, 768][150528, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %add_8), kwargs = {})
#   return %mul_8
triton_poi_fused__unsafe_view_addmm_gelu_11 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1809408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_11(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 768)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oz/cozdaqmgfmce4bwchahyg66wjcq6jnecg3wottwjl6s6l2oxpufi.py
# Topologically Sorted Source Nodes: [x_11, mul_2, x_13, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_2 => add_10, add_11, clone_4, mul_10, mul_11, rsqrt_2, sub_3, var_mean_2
#   mul_2 => mul_9
#   x_11 => add_tensor_75, view_20
#   x_13 => add_9
# Graph fragment:
#   %add_5 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=add_5]
#   %arg15_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg21_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %mm_default_75 : Tensor "f32[196, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_75]
#   %getitem_5 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf30 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf30]
#   %arg23_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %add_tensor_75 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_75), kwargs = {})
#   %view_20 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_75, [1, 196, 192]), kwargs = {})
#   %mul_9 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %view_20), kwargs = {})
#   %add_9 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_9), kwargs = {})
#   %clone_4 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_9,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_4, %getitem_5), kwargs = {})
#   %add_10 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_10 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_2), kwargs = {})
#   %mul_11 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %arg24_1), kwargs = {})
#   return %getitem_5,%buf30,%add_11
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 605184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 192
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr3 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 192.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pw/cpwaiksrjqwlauplr4w2e4ah5clfp3iurjglfrfnztakk5znfpws.py
# Topologically Sorted Source Nodes: [x_11, mul_2, x_13, x_15, mul_4, x_17, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_3 => add_15, add_16, clone_7, mul_14, mul_15, rsqrt_3, sub_5, var_mean_3
#   mul_2 => mul_9
#   mul_4 => mul_13
#   x_11 => add_tensor_75, view_20
#   x_13 => add_9
#   x_15 => add_tensor_74, view_36
#   x_17 => add_14
# Graph fragment:
#   %add_5 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=add_5]
#   %arg15_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg21_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %mm_default_75 : Tensor "f32[196, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_75]
#   %arg22_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg32_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %mm_default_74 : Tensor "f32[196, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_74]
#   %add_14 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=add_14]
#   %getitem_7 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf48 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf48]
#   %arg34_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %add_tensor_75 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_75), kwargs = {})
#   %view_20 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_75, [1, 196, 192]), kwargs = {})
#   %mul_9 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg15_1, %view_20), kwargs = {})
#   %add_9 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %mul_9), kwargs = {})
#   %add_tensor_74 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg32_1, %mm_default_74), kwargs = {})
#   %view_36 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_74, [1, 196, 192]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg22_1, %view_36), kwargs = {})
#   %add_14 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %mul_13), kwargs = {})
#   %clone_7 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_14,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_7, %getitem_7), kwargs = {})
#   %add_15 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg34_1), kwargs = {})
#   %add_16 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg35_1), kwargs = {})
#   return %add_14,%getitem_7,%buf48,%add_16
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1058304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 192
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr5 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp35 = tl.load(in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp37 = tl.load(in_ptr7 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp10 = tmp8 + tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tmp6 + tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tmp16 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp21 = (tmp19 / tmp20)
    tmp22 = tmp13 - tmp21
    tmp23 = tmp22 * tmp22
    tmp24 = tl.broadcast_to(tmp23, [XBLOCK, R0_BLOCK])
    tmp26 = tl.where(r0_mask & xmask, tmp24, 0)
    tmp27 = tl.sum(tmp26, 1)[:, None].to(tl.float32)
    tmp28 = tmp12 - tmp21
    tmp29 = tl.full([1, 1], 192.0, tl.float32)
    tmp30 = (tmp27 / tmp29)
    tmp31 = tl.full([1, 1], 1e-06, tl.float32)
    tmp32 = tmp30 + tmp31
    tmp33 = libdevice.rsqrt(tmp32)
    tmp34 = tmp28 * tmp33
    tmp36 = tmp34 * tmp35
    tmp38 = tmp36 + tmp37
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp12, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp38, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yl/cylynafegsr7hfrvptu2xua4yevfuwvp57lwebcbdvttz2tgqikn.py
# Topologically Sorted Source Nodes: [cls_tokens, x_241, mul_71, x_243, u], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   cls_tokens => expand_96
#   mul_71 => mul_239
#   u => cat
#   x_241 => add_tensor_6, view_480
#   x_243 => add_216
# Graph fragment:
#   %arg436_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg436_1]
#   %expand_96 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%arg436_1, [1, -1, -1]), kwargs = {})
#   %add_tensor_6 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg435_1, %mm_default_6), kwargs = {})
#   %view_480 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 196, 192]), kwargs = {})
#   %mul_239 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg429_1, %view_480), kwargs = {})
#   %add_216 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_212, %mul_239), kwargs = {})
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%expand_96, %add_216], 1), kwargs = {})
#   return %buf604
triton_poi_fused__unsafe_view_add_addmm_cat_expand_mul_14 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_cat_expand_mul_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_cat_expand_mul_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_cat_expand_mul_14(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.store(out_ptr0 + (x0), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h3/ch3a52nrd2t5qy4a6rhzuptthto4hpburtbfgqgalg7g4kvrxtlc.py
# Topologically Sorted Source Nodes: [x_241, mul_71, x_243, u_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat]
# Source node to ATen node mapping:
#   mul_71 => mul_239
#   u_1 => cat_1
#   x_241 => add_tensor_6, view_480
#   x_243 => add_216
# Graph fragment:
#   %add_212 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0" = PlaceHolder[target=add_212]
#   %arg429_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg429_1]
#   %arg435_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg435_1]
#   %mm_default_6 : Tensor "f32[196, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %add_216 : Tensor "f32[1, 196, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_216]
#   %add_tensor_6 : Tensor "f32[196, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg435_1, %mm_default_6), kwargs = {})
#   %view_480 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 196, 192]), kwargs = {})
#   %mul_239 : Tensor "f32[1, 196, 192][37632, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg429_1, %view_480), kwargs = {})
#   %add_216 : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_212, %mul_239), kwargs = {})
#   %cat_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%add_223, %add_216], 1), kwargs = {})
#   return %add_216,%buf628
triton_poi_fused__unsafe_view_add_addmm_cat_mul_15 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_cat_mul_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_cat_mul_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 904704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_cat_mul_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 192)
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr3 + (x2), xmask)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tl.store(out_ptr0 + (x2), tmp6, xmask)
    tl.store(out_ptr1 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/t5/ct55eszty46eoqjlvgiozfyr5o3e4jmgzjrmhcs3x72pyhaar2vj.py
# Topologically Sorted Source Nodes: [layer_norm_48], Original ATen: [aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_48 => add_217, add_218, mul_240, mul_241, rsqrt_48, sub_72, var_mean_48
# Graph fragment:
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=cat]
#   %getitem_97 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_97]
#   %buf608 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf608]
#   %arg438_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg438_1]
#   %arg439_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg439_1]
#   %var_mean_48 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_72 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_97), kwargs = {})
#   %add_217 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_96, 1e-06), kwargs = {})
#   %rsqrt_48 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_217,), kwargs = {})
#   %mul_240 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_72, %rsqrt_48), kwargs = {})
#   %mul_241 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_240, %arg438_1), kwargs = {})
#   %add_218 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_241, %arg439_1), kwargs = {})
#   return %getitem_97,%buf608,%add_218
triton_per_fused_native_layer_norm_16 = async_compile.triton('triton_per_fused_native_layer_norm_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 455424}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_16(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
    r0_numel = 192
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 192.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-06, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jp/cjp6t7cbuxwhfbwlwpa76xhrx37y5zlhfs5fjdg763ydgjsr2irv.py
# Topologically Sorted Source Nodes: [cls_tokens, x_cls_2, mul_72, x_cls_4, layer_norm_49], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_tokens => expand_96
#   layer_norm_49 => add_220, add_221, mul_243, mul_244, rsqrt_49, sub_73, var_mean_49
#   mul_72 => mul_242
#   x_cls_2 => add_tensor_5, view_490
#   x_cls_4 => add_219
# Graph fragment:
#   %arg436_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg436_1]
#   %arg437_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg437_1]
#   %arg447_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg447_1]
#   %mm_default_5 : Tensor "f32[1, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %getitem_103 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=getitem_103]
#   %buf621 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=buf621]
#   %arg449_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg449_1]
#   %arg450_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg450_1]
#   %expand_96 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%arg436_1, [1, -1, -1]), kwargs = {})
#   %add_tensor_5 : Tensor "f32[1, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg447_1, %mm_default_5), kwargs = {})
#   %view_490 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 1, 192]), kwargs = {})
#   %mul_242 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg437_1, %view_490), kwargs = {})
#   %add_219 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%expand_96, %mul_242), kwargs = {})
#   %var_mean_49 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_219, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_73 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_219, %getitem_103), kwargs = {})
#   %add_220 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_102, 1e-06), kwargs = {})
#   %rsqrt_49 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_220,), kwargs = {})
#   %mul_243 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, %rsqrt_49), kwargs = {})
#   %mul_244 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_243, %arg449_1), kwargs = {})
#   %add_221 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_244, %arg450_1), kwargs = {})
#   return %getitem_103,%buf621,%add_221
triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 6144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 192
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr5 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 192.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(out_ptr2 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp32, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sq/csqgz5vmivy4na3qc6cytp4de7vcwxrd5os3dguobufyshloatyh.py
# Topologically Sorted Source Nodes: [x_244, x_245], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_244 => add_tensor_4, view_492
#   x_245 => add_222, erf_24, mul_245, mul_246, mul_247
# Graph fragment:
#   %arg452_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg452_1]
#   %mm_default_4 : Tensor "f32[1, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %add_tensor_4 : Tensor "f32[1, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg452_1, %mm_default_4), kwargs = {})
#   %view_492 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 1, 768]), kwargs = {})
#   %mul_245 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_492, 0.5), kwargs = {})
#   %mul_246 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_492, 0.7071067811865476), kwargs = {})
#   %erf_24 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_246,), kwargs = {})
#   %add_222 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_24, 1), kwargs = {})
#   %mul_247 : Tensor "f32[1, 1, 768][768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_245, %add_222), kwargs = {})
#   return %mul_247
triton_poi_fused__unsafe_view_addmm_gelu_18 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 12288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_18(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(in_out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5t/c5tuzk4ghppklfxh5vmay7fpfkxgkr5mzw3wlghhivc225ahgbl2.py
# Topologically Sorted Source Nodes: [cls_tokens, x_cls_2, mul_72, x_cls_4, x_247, mul_73, x_cls_5], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   cls_tokens => expand_96
#   mul_72 => mul_242
#   mul_73 => mul_248
#   x_247 => add_tensor_3, view_494
#   x_cls_2 => add_tensor_5, view_490
#   x_cls_4 => add_219
#   x_cls_5 => add_223
# Graph fragment:
#   %arg436_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg436_1]
#   %arg437_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg437_1]
#   %arg447_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg447_1]
#   %mm_default_5 : Tensor "f32[1, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %arg448_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg448_1]
#   %arg454_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg454_1]
#   %mm_default_3 : Tensor "f32[1, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %expand_96 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%arg436_1, [1, -1, -1]), kwargs = {})
#   %add_tensor_5 : Tensor "f32[1, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg447_1, %mm_default_5), kwargs = {})
#   %view_490 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 1, 192]), kwargs = {})
#   %mul_242 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg437_1, %view_490), kwargs = {})
#   %add_219 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%expand_96, %mul_242), kwargs = {})
#   %add_tensor_3 : Tensor "f32[1, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg454_1, %mm_default_3), kwargs = {})
#   %view_494 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 1, 192]), kwargs = {})
#   %mul_248 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg448_1, %view_494), kwargs = {})
#   %add_223 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_219, %mul_248), kwargs = {})
#   return %add_223
triton_poi_fused__unsafe_view_add_addmm_expand_mul_19 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_expand_mul_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_expand_mul_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_expand_mul_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask)
    tmp2 = tl.load(in_ptr2 + (x0), xmask)
    tmp3 = tl.load(in_ptr3 + (x0), xmask)
    tmp7 = tl.load(in_ptr4 + (x0), xmask)
    tmp8 = tl.load(in_ptr5 + (x0), xmask)
    tmp9 = tl.load(in_ptr6 + (x0), xmask)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp10 = tmp8 + tmp9
    tmp11 = tmp7 * tmp10
    tmp12 = tmp6 + tmp11
    tl.store(out_ptr0 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tu/ctub2j7krwfzb6jmsy5ggvjbhfsiem3wfkzm2makj2bso74fof4x.py
# Topologically Sorted Source Nodes: [x_cls_8, mul_74, x_cls_10, x_252, mul_75, x_cls_11, x_254, x_255], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   mul_74 => mul_251
#   mul_75 => mul_257
#   x_252 => add_tensor, view_508
#   x_254 => cat_2
#   x_255 => add_231, add_232, mul_258, mul_259, rsqrt_52, sub_76, var_mean_52
#   x_cls_10 => add_226
#   x_cls_11 => add_230
#   x_cls_8 => add_tensor_2, view_504
# Graph fragment:
#   %add_223 : Tensor "f32[1, 1, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_223]
#   %arg455_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg455_1]
#   %arg465_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg465_1]
#   %mm_default_2 : Tensor "f32[1, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %arg466_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg466_1]
#   %arg472_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg472_1]
#   %mm_default : Tensor "f32[1, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_216 : Tensor "f32[1, 196, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_216]
#   %cat_2 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=cat_2]
#   %getitem_113 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_113]
#   %buf652 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf652]
#   %arg473_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg473_1]
#   %arg474_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg474_1]
#   %add_tensor_2 : Tensor "f32[1, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg465_1, %mm_default_2), kwargs = {})
#   %view_504 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [1, 1, 192]), kwargs = {})
#   %mul_251 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg455_1, %view_504), kwargs = {})
#   %add_226 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_223, %mul_251), kwargs = {})
#   %add_tensor : Tensor "f32[1, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg472_1, %mm_default), kwargs = {})
#   %view_508 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 1, 192]), kwargs = {})
#   %mul_257 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg466_1, %view_508), kwargs = {})
#   %add_230 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_226, %mul_257), kwargs = {})
#   %cat_2 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%add_230, %add_216], 1), kwargs = {})
#   %var_mean_52 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_2, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_76 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_2, %getitem_113), kwargs = {})
#   %add_231 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_112, 1e-06), kwargs = {})
#   %rsqrt_52 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_231,), kwargs = {})
#   %mul_258 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_76, %rsqrt_52), kwargs = {})
#   %mul_259 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_258, %arg473_1), kwargs = {})
#   %add_232 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_259, %arg474_1), kwargs = {})
#   return %cat_2,%getitem_113,%buf652,%add_232
triton_per_fused__unsafe_view_add_addmm_cat_mul_native_layer_norm_20 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_mul_native_layer_norm_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_mul_native_layer_norm_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 460032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_mul_native_layer_norm_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
    r0_numel = 192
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
    x0 = xindex
    r0_1 = r0_index
    tmp49 = tl.load(in_ptr8 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp51 = tl.load(in_ptr9 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tmp9 + tmp10
    tmp12 = tmp8 * tmp11
    tmp13 = tmp7 + tmp12
    tmp14 = tl.load(in_ptr4 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.load(in_ptr5 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.load(in_ptr6 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp17 = tmp15 + tmp16
    tmp18 = tmp14 * tmp17
    tmp19 = tmp13 + tmp18
    tmp20 = tl.full(tmp19.shape, 0.0, tmp19.dtype)
    tmp21 = tl.where(tmp6, tmp19, tmp20)
    tmp22 = tmp0 >= tmp5
    tmp23 = tl.full([1, 1], 197, tl.int64)
    tmp24 = tmp0 < tmp23
    tmp25 = tl.load(in_ptr7 + (r0_1 + 192*((-1) + x0)), r0_mask & tmp22 & xmask, eviction_policy='evict_first', other=0.0)
    tmp26 = tl.where(tmp6, tmp21, tmp25)
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
    tmp29 = tl.where(r0_mask & xmask, tmp27, 0)
    tmp30 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
    tmp32 = tl.where(r0_mask & xmask, tmp30, 0)
    tmp33 = tl.sum(tmp32, 1)[:, None].to(tl.float32)
    tmp34 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp35 = (tmp33 / tmp34)
    tmp36 = tmp27 - tmp35
    tmp37 = tmp36 * tmp36
    tmp38 = tl.broadcast_to(tmp37, [XBLOCK, R0_BLOCK])
    tmp40 = tl.where(r0_mask & xmask, tmp38, 0)
    tmp41 = tl.sum(tmp40, 1)[:, None].to(tl.float32)
    tmp42 = tmp26 - tmp35
    tmp43 = tl.full([1, 1], 192.0, tl.float32)
    tmp44 = (tmp41 / tmp43)
    tmp45 = tl.full([1, 1], 1e-06, tl.float32)
    tmp46 = tmp44 + tmp45
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp42 * tmp47
    tmp50 = tmp48 * tmp49
    tmp52 = tmp50 + tmp51
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp52, r0_mask & xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((1, 3, 224, 224), (192, 3, 16, 16)), ((150528, 50176, 224, 1), (768, 256, 16, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf0 = extern_kernels.convolution(arg0_1, arg1_1, stride=(16, 16), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf0, (1, 192, 14, 14), (37632, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg0_1
            del arg1_1
            assert_size_stride_grouped((arg2_1, arg3_1), ((192, ), (1, 196, 192)), ((1, ), (37632, 192, 1)), 'input')
            buf1 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            buf3 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_native_layer_norm_transpose_view_0.run(buf0, arg2_1, arg3_1, buf1, buf2, buf3, 196, 2, 96, stream=raw_stream0)
            buf4 = empty_strided_cuda((1, 196, 1), (196, 1, 196), torch.float32)
            buf5 = empty_strided_cuda((1, 196, 1), (196, 1, 196), torch.float32)
            # Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_native_layer_norm_transpose_view_1.run(buf1, buf2, buf3, buf4, buf5, 196, 2, stream=raw_stream0)
            del buf1
            del buf2
            del buf3
            assert_size_stride_grouped((arg5_1, arg6_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf7 = empty_strided_cuda((1, 196, 192), (37632, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_native_layer_norm_transpose_view_2.run(buf0, arg2_1, arg3_1, buf4, buf5, arg5_1, arg6_1, buf7, 196, 192, stream=raw_stream0)
            del arg5_1
            del arg6_1
            del buf4
            del buf5
            assert_size_stride_grouped((arg8_1, arg7_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf8 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, layer_norm, linear], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg8_1, reinterpret_tensor(buf7, (196, 192), (192, 1), 0), reinterpret_tensor(arg7_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf8)
            del arg7_1
            del arg8_1
            buf9 = reinterpret_tensor(buf7, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [linear, reshape, qkv, getitem, q], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf8, buf9, 37632, stream=raw_stream0)
            buf10 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, reshape, qkv, getitem, q, attn, k, transpose_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf9, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf8, (4, 48, 196), (48, 1, 576), 192), out=buf10)
            assert_size_stride_grouped((arg9_1, arg10_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf11 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn, permute_1, linear_1], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf10, arg9_1, arg10_1, buf11, 153664, stream=raw_stream0)
            del arg10_1
            del arg9_1
            del buf10
            buf12 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf13 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf11, buf12, buf13, 1568, 98, stream=raw_stream0)
            buf14 = empty_strided_cuda((1, 4, 196, 1), (784, 196, 1, 784), torch.float32)
            buf15 = empty_strided_cuda((1, 4, 196, 1), (784, 196, 1, 784), torch.float32)
            # Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf12, buf13, buf14, buf15, 196, 4, 2, stream=raw_stream0)
            del buf12
            del buf13
            buf16 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_1, attn_2], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf11, buf14, buf15, buf16, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg11_1, arg12_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf17 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [attn_1, attn_2, permute_3, linear_2], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf16, arg11_1, arg12_1, buf17, 153664, stream=raw_stream0)
            del arg11_1
            del arg12_1
            del buf16
            buf18 = reinterpret_tensor(buf9, (4, 196, 48), (9408, 48, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [linear, reshape, qkv, attn_3, matmul_1, v], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf17, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf8, (4, 196, 48), (48, 576, 1), 384), out=buf18)
            del buf17
            del buf8
            buf19 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_1, transpose_2, x_4], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf18, buf19, 37632, stream=raw_stream0)
            assert_size_stride(arg13_1, (192, 192), (192, 1), 'input')
            buf20 = reinterpret_tensor(buf18, (196, 192), (192, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, transpose_2, x_4, x_5], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (196, 192), (192, 1), 0), reinterpret_tensor(arg13_1, (192, 192), (1, 192), 0), out=buf20)
            del arg13_1
            assert_size_stride_grouped((arg4_1, arg14_1, arg16_1, arg17_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf21 = reinterpret_tensor(buf20, (1, 196, 192), (37632, 192, 1), 0); del buf20  # reuse
            buf25 = reinterpret_tensor(buf19, (1, 196, 192), (37632, 192, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [x, flatten, x_1, x_2, x_5, mul_1, x_7, layer_norm_1], Original ATen: [aten.convolution, aten.view, aten.transpose, aten.add, aten.addmm, aten._unsafe_view, aten.mul, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_transpose_view_10.run(buf21, buf0, arg2_1, arg3_1, arg4_1, arg14_1, arg16_1, arg17_1, buf25, 196, 192, stream=raw_stream0)
            del arg14_1
            del arg16_1
            del arg17_1
            del arg2_1
            del arg3_1
            del arg4_1
            assert_size_stride(arg18_1, (768, 192), (192, 1), 'input')
            buf26 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_1, x_8], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf25, (196, 192), (192, 1), 0), reinterpret_tensor(arg18_1, (192, 768), (1, 192), 0), out=buf26)
            del arg18_1
            assert_size_stride(arg19_1, (768, ), (1, ), 'input')
            buf27 = reinterpret_tensor(buf26, (1, 196, 768), (150528, 768, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [x_8, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf27, arg19_1, 150528, stream=raw_stream0)
            del arg19_1
            assert_size_stride(arg20_1, (192, 768), (768, 1), 'input')
            buf28 = reinterpret_tensor(buf25, (196, 192), (192, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [x_8, x_9, x_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf27, (196, 768), (768, 1), 0), reinterpret_tensor(arg20_1, (768, 192), (1, 768), 0), out=buf28)
            del arg20_1
            del buf27
            assert_size_stride_grouped((arg15_1, arg21_1, arg23_1, arg24_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf32 = reinterpret_tensor(buf0, (1, 196, 192), (37632, 192, 1), 0); del buf0  # reuse
            # Topologically Sorted Source Nodes: [x_11, mul_2, x_13, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf21, arg15_1, arg21_1, buf28, arg23_1, arg24_1, buf32, 196, 192, stream=raw_stream0)
            del arg23_1
            del arg24_1
            assert_size_stride_grouped((arg26_1, arg25_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf33 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_11, mul_2, x_13, layer_norm_2, linear_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg26_1, reinterpret_tensor(buf32, (196, 192), (192, 1), 0), reinterpret_tensor(arg25_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf33)
            del arg25_1
            del arg26_1
            buf34 = reinterpret_tensor(buf32, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv_1, getitem_3, q_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf33, buf34, 37632, stream=raw_stream0)
            buf35 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv_1, getitem_3, q_1, attn_5, k_1, transpose_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf34, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf33, (4, 48, 196), (48, 1, 576), 192), out=buf35)
            del buf34
            assert_size_stride_grouped((arg27_1, arg28_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf36 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_5, permute_6, linear_7], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf35, arg27_1, arg28_1, buf36, 153664, stream=raw_stream0)
            del arg27_1
            del arg28_1
            del buf35
            buf37 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf38 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_6, attn_7], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf36, buf37, buf38, 1568, 98, stream=raw_stream0)
            buf39 = buf15; del buf15  # reuse
            buf40 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [attn_6, attn_7], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf37, buf38, buf39, buf40, 196, 4, 2, stream=raw_stream0)
            del buf37
            del buf38
            buf41 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_6, attn_7], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf36, buf39, buf40, buf41, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg29_1, arg30_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf42 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [attn_6, attn_7, permute_8, linear_8], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf41, arg29_1, arg30_1, buf42, 153664, stream=raw_stream0)
            del arg29_1
            del arg30_1
            del buf41
            buf43 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv_1, attn_8, matmul_3, v_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf42, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf33, (4, 196, 48), (48, 576, 1), 384), out=buf43)
            del buf33
            del buf42
            buf44 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_3, transpose_4, x_14], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf43, buf44, 37632, stream=raw_stream0)
            assert_size_stride(arg31_1, (192, 192), (192, 1), 'input')
            buf45 = reinterpret_tensor(buf43, (196, 192), (192, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [matmul_3, transpose_4, x_14, x_15], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf44, (196, 192), (192, 1), 0), reinterpret_tensor(arg31_1, (192, 192), (1, 192), 0), out=buf45)
            del arg31_1
            assert_size_stride_grouped((arg22_1, arg32_1, arg34_1, arg35_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf46 = buf21; del buf21  # reuse
            buf50 = reinterpret_tensor(buf44, (1, 196, 192), (37632, 192, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [x_11, mul_2, x_13, x_15, mul_4, x_17, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf46, arg15_1, arg21_1, buf28, arg22_1, arg32_1, buf45, arg34_1, arg35_1, buf50, 196, 192, stream=raw_stream0)
            del arg15_1
            del arg21_1
            del arg22_1
            del arg32_1
            del arg34_1
            del arg35_1
            del buf28
            assert_size_stride(arg36_1, (768, 192), (192, 1), 'input')
            buf51 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, x_18], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf50, (196, 192), (192, 1), 0), reinterpret_tensor(arg36_1, (192, 768), (1, 192), 0), out=buf51)
            del arg36_1
            assert_size_stride(arg37_1, (768, ), (1, ), 'input')
            buf52 = reinterpret_tensor(buf51, (1, 196, 768), (150528, 768, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [x_18, x_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf52, arg37_1, 150528, stream=raw_stream0)
            del arg37_1
            assert_size_stride(arg38_1, (192, 768), (768, 1), 'input')
            buf53 = reinterpret_tensor(buf50, (196, 192), (192, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [x_18, x_19, x_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf52, (196, 768), (768, 1), 0), reinterpret_tensor(arg38_1, (768, 192), (1, 768), 0), out=buf53)
            del arg38_1
            del buf52
            assert_size_stride_grouped((arg33_1, arg39_1, arg41_1, arg42_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf57 = reinterpret_tensor(buf45, (1, 196, 192), (37632, 192, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [x_21, mul_5, x_23, layer_norm_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf46, arg33_1, arg39_1, buf53, arg41_1, arg42_1, buf57, 196, 192, stream=raw_stream0)
            del arg41_1
            del arg42_1
            assert_size_stride_grouped((arg44_1, arg43_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf58 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_21, mul_5, x_23, layer_norm_4, linear_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg44_1, reinterpret_tensor(buf57, (196, 192), (192, 1), 0), reinterpret_tensor(arg43_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf58)
            del arg43_1
            del arg44_1
            buf59 = reinterpret_tensor(buf57, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [linear_12, reshape_4, qkv_2, getitem_6, q_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf58, buf59, 37632, stream=raw_stream0)
            buf60 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_12, reshape_4, qkv_2, getitem_6, q_2, attn_10, k_2, transpose_5], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf59, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf58, (4, 48, 196), (48, 1, 576), 192), out=buf60)
            del buf59
            assert_size_stride_grouped((arg45_1, arg46_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf61 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_10, permute_11, linear_13], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf60, arg45_1, arg46_1, buf61, 153664, stream=raw_stream0)
            del arg45_1
            del arg46_1
            del buf60
            buf62 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf63 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_11, attn_12], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf61, buf62, buf63, 1568, 98, stream=raw_stream0)
            buf64 = buf40; del buf40  # reuse
            buf65 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [attn_11, attn_12], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf62, buf63, buf64, buf65, 196, 4, 2, stream=raw_stream0)
            del buf62
            del buf63
            buf66 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_11, attn_12], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf61, buf64, buf65, buf66, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg47_1, arg48_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf67 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [attn_11, attn_12, permute_13, linear_14], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf66, arg47_1, arg48_1, buf67, 153664, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del buf66
            buf68 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_12, reshape_4, qkv_2, attn_13, matmul_5, v_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf67, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf58, (4, 196, 48), (48, 576, 1), 384), out=buf68)
            del buf58
            del buf67
            buf69 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_5, transpose_6, x_24], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf68, buf69, 37632, stream=raw_stream0)
            assert_size_stride(arg49_1, (192, 192), (192, 1), 'input')
            buf70 = reinterpret_tensor(buf68, (196, 192), (192, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [matmul_5, transpose_6, x_24, x_25], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf69, (196, 192), (192, 1), 0), reinterpret_tensor(arg49_1, (192, 192), (1, 192), 0), out=buf70)
            del arg49_1
            assert_size_stride_grouped((arg40_1, arg50_1, arg52_1, arg53_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf46; del buf46  # reuse
            buf75 = reinterpret_tensor(buf69, (1, 196, 192), (37632, 192, 1), 0); del buf69  # reuse
            # Topologically Sorted Source Nodes: [x_21, mul_5, x_23, x_25, mul_7, x_27, layer_norm_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf71, arg33_1, arg39_1, buf53, arg40_1, arg50_1, buf70, arg52_1, arg53_1, buf75, 196, 192, stream=raw_stream0)
            del arg33_1
            del arg39_1
            del arg40_1
            del arg50_1
            del arg52_1
            del arg53_1
            del buf53
            assert_size_stride(arg54_1, (768, 192), (192, 1), 'input')
            buf76 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_5, x_28], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf75, (196, 192), (192, 1), 0), reinterpret_tensor(arg54_1, (192, 768), (1, 192), 0), out=buf76)
            del arg54_1
            assert_size_stride(arg55_1, (768, ), (1, ), 'input')
            buf77 = reinterpret_tensor(buf76, (1, 196, 768), (150528, 768, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf77, arg55_1, 150528, stream=raw_stream0)
            del arg55_1
            assert_size_stride(arg56_1, (192, 768), (768, 1), 'input')
            buf78 = reinterpret_tensor(buf75, (196, 192), (192, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, x_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf77, (196, 768), (768, 1), 0), reinterpret_tensor(arg56_1, (768, 192), (1, 768), 0), out=buf78)
            del arg56_1
            del buf77
            assert_size_stride_grouped((arg51_1, arg57_1, arg59_1, arg60_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf82 = reinterpret_tensor(buf70, (1, 196, 192), (37632, 192, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [x_31, mul_8, x_33, layer_norm_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf71, arg51_1, arg57_1, buf78, arg59_1, arg60_1, buf82, 196, 192, stream=raw_stream0)
            del arg59_1
            del arg60_1
            assert_size_stride_grouped((arg62_1, arg61_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf83 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_31, mul_8, x_33, layer_norm_6, linear_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg62_1, reinterpret_tensor(buf82, (196, 192), (192, 1), 0), reinterpret_tensor(arg61_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf83)
            del arg61_1
            del arg62_1
            buf84 = reinterpret_tensor(buf82, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [linear_18, reshape_6, qkv_3, getitem_9, q_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf83, buf84, 37632, stream=raw_stream0)
            buf85 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_18, reshape_6, qkv_3, getitem_9, q_3, attn_15, k_3, transpose_7], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf84, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf83, (4, 48, 196), (48, 1, 576), 192), out=buf85)
            del buf84
            assert_size_stride_grouped((arg63_1, arg64_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf86 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_15, permute_16, linear_19], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf85, arg63_1, arg64_1, buf86, 153664, stream=raw_stream0)
            del arg63_1
            del arg64_1
            del buf85
            buf87 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf88 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_16, attn_17], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf86, buf87, buf88, 1568, 98, stream=raw_stream0)
            buf89 = buf65; del buf65  # reuse
            buf90 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [attn_16, attn_17], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf87, buf88, buf89, buf90, 196, 4, 2, stream=raw_stream0)
            del buf87
            del buf88
            buf91 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_16, attn_17], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf86, buf89, buf90, buf91, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg65_1, arg66_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf92 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [attn_16, attn_17, permute_18, linear_20], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf91, arg65_1, arg66_1, buf92, 153664, stream=raw_stream0)
            del arg65_1
            del arg66_1
            del buf91
            buf93 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_18, reshape_6, qkv_3, attn_18, matmul_7, v_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf92, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf83, (4, 196, 48), (48, 576, 1), 384), out=buf93)
            del buf83
            del buf92
            buf94 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_7, transpose_8, x_34], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf93, buf94, 37632, stream=raw_stream0)
            assert_size_stride(arg67_1, (192, 192), (192, 1), 'input')
            buf95 = reinterpret_tensor(buf93, (196, 192), (192, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [matmul_7, transpose_8, x_34, x_35], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf94, (196, 192), (192, 1), 0), reinterpret_tensor(arg67_1, (192, 192), (1, 192), 0), out=buf95)
            del arg67_1
            assert_size_stride_grouped((arg58_1, arg68_1, arg70_1, arg71_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf96 = buf71; del buf71  # reuse
            buf100 = reinterpret_tensor(buf94, (1, 196, 192), (37632, 192, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [x_31, mul_8, x_33, x_35, mul_10, x_37, layer_norm_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf96, arg51_1, arg57_1, buf78, arg58_1, arg68_1, buf95, arg70_1, arg71_1, buf100, 196, 192, stream=raw_stream0)
            del arg51_1
            del arg57_1
            del arg58_1
            del arg68_1
            del arg70_1
            del arg71_1
            del buf78
            assert_size_stride(arg72_1, (768, 192), (192, 1), 'input')
            buf101 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_7, x_38], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf100, (196, 192), (192, 1), 0), reinterpret_tensor(arg72_1, (192, 768), (1, 192), 0), out=buf101)
            del arg72_1
            assert_size_stride(arg73_1, (768, ), (1, ), 'input')
            buf102 = reinterpret_tensor(buf101, (1, 196, 768), (150528, 768, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf102, arg73_1, 150528, stream=raw_stream0)
            del arg73_1
            assert_size_stride(arg74_1, (192, 768), (768, 1), 'input')
            buf103 = reinterpret_tensor(buf100, (196, 192), (192, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39, x_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf102, (196, 768), (768, 1), 0), reinterpret_tensor(arg74_1, (768, 192), (1, 768), 0), out=buf103)
            del arg74_1
            del buf102
            assert_size_stride_grouped((arg69_1, arg75_1, arg77_1, arg78_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf107 = reinterpret_tensor(buf95, (1, 196, 192), (37632, 192, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [x_41, mul_11, x_43, layer_norm_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf96, arg69_1, arg75_1, buf103, arg77_1, arg78_1, buf107, 196, 192, stream=raw_stream0)
            del arg77_1
            del arg78_1
            assert_size_stride_grouped((arg80_1, arg79_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf108 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_41, mul_11, x_43, layer_norm_8, linear_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg80_1, reinterpret_tensor(buf107, (196, 192), (192, 1), 0), reinterpret_tensor(arg79_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf108)
            del arg79_1
            del arg80_1
            buf109 = reinterpret_tensor(buf107, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [linear_24, reshape_8, qkv_4, getitem_12, q_4], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf108, buf109, 37632, stream=raw_stream0)
            buf110 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_24, reshape_8, qkv_4, getitem_12, q_4, attn_20, k_4, transpose_9], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf109, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf108, (4, 48, 196), (48, 1, 576), 192), out=buf110)
            del buf109
            assert_size_stride_grouped((arg81_1, arg82_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf111 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_20, permute_21, linear_25], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf110, arg81_1, arg82_1, buf111, 153664, stream=raw_stream0)
            del arg81_1
            del arg82_1
            del buf110
            buf112 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf113 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_21, attn_22], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf111, buf112, buf113, 1568, 98, stream=raw_stream0)
            buf114 = buf90; del buf90  # reuse
            buf115 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [attn_21, attn_22], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf112, buf113, buf114, buf115, 196, 4, 2, stream=raw_stream0)
            del buf112
            del buf113
            buf116 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_21, attn_22], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf111, buf114, buf115, buf116, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg83_1, arg84_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf117 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [attn_21, attn_22, permute_23, linear_26], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf116, arg83_1, arg84_1, buf117, 153664, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del buf116
            buf118 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_24, reshape_8, qkv_4, attn_23, matmul_9, v_4], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf117, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf108, (4, 196, 48), (48, 576, 1), 384), out=buf118)
            del buf108
            del buf117
            buf119 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_9, transpose_10, x_44], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf118, buf119, 37632, stream=raw_stream0)
            assert_size_stride(arg85_1, (192, 192), (192, 1), 'input')
            buf120 = reinterpret_tensor(buf118, (196, 192), (192, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [matmul_9, transpose_10, x_44, x_45], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf119, (196, 192), (192, 1), 0), reinterpret_tensor(arg85_1, (192, 192), (1, 192), 0), out=buf120)
            del arg85_1
            assert_size_stride_grouped((arg76_1, arg86_1, arg88_1, arg89_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf121 = buf96; del buf96  # reuse
            buf125 = reinterpret_tensor(buf119, (1, 196, 192), (37632, 192, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [x_41, mul_11, x_43, x_45, mul_13, x_47, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf121, arg69_1, arg75_1, buf103, arg76_1, arg86_1, buf120, arg88_1, arg89_1, buf125, 196, 192, stream=raw_stream0)
            del arg69_1
            del arg75_1
            del arg76_1
            del arg86_1
            del arg88_1
            del arg89_1
            del buf103
            assert_size_stride(arg90_1, (768, 192), (192, 1), 'input')
            buf126 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_9, x_48], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf125, (196, 192), (192, 1), 0), reinterpret_tensor(arg90_1, (192, 768), (1, 192), 0), out=buf126)
            del arg90_1
            assert_size_stride(arg91_1, (768, ), (1, ), 'input')
            buf127 = reinterpret_tensor(buf126, (1, 196, 768), (150528, 768, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf127, arg91_1, 150528, stream=raw_stream0)
            del arg91_1
            assert_size_stride(arg92_1, (192, 768), (768, 1), 'input')
            buf128 = reinterpret_tensor(buf125, (196, 192), (192, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [x_48, x_49, x_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf127, (196, 768), (768, 1), 0), reinterpret_tensor(arg92_1, (768, 192), (1, 768), 0), out=buf128)
            del arg92_1
            del buf127
            assert_size_stride_grouped((arg87_1, arg93_1, arg95_1, arg96_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = reinterpret_tensor(buf120, (1, 196, 192), (37632, 192, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [x_51, mul_14, x_53, layer_norm_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf121, arg87_1, arg93_1, buf128, arg95_1, arg96_1, buf132, 196, 192, stream=raw_stream0)
            del arg95_1
            del arg96_1
            assert_size_stride_grouped((arg98_1, arg97_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf133 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_51, mul_14, x_53, layer_norm_10, linear_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg98_1, reinterpret_tensor(buf132, (196, 192), (192, 1), 0), reinterpret_tensor(arg97_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf133)
            del arg97_1
            del arg98_1
            buf134 = reinterpret_tensor(buf132, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [linear_30, reshape_10, qkv_5, getitem_15, q_5], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf133, buf134, 37632, stream=raw_stream0)
            buf135 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_30, reshape_10, qkv_5, getitem_15, q_5, attn_25, k_5, transpose_11], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf134, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf133, (4, 48, 196), (48, 1, 576), 192), out=buf135)
            del buf134
            assert_size_stride_grouped((arg99_1, arg100_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf136 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_25, permute_26, linear_31], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf135, arg99_1, arg100_1, buf136, 153664, stream=raw_stream0)
            del arg100_1
            del arg99_1
            del buf135
            buf137 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf138 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_26, attn_27], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf136, buf137, buf138, 1568, 98, stream=raw_stream0)
            buf139 = buf115; del buf115  # reuse
            buf140 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [attn_26, attn_27], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf137, buf138, buf139, buf140, 196, 4, 2, stream=raw_stream0)
            del buf137
            del buf138
            buf141 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_26, attn_27], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf136, buf139, buf140, buf141, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg101_1, arg102_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf142 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [attn_26, attn_27, permute_28, linear_32], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf141, arg101_1, arg102_1, buf142, 153664, stream=raw_stream0)
            del arg101_1
            del arg102_1
            del buf141
            buf143 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_30, reshape_10, qkv_5, attn_28, matmul_11, v_5], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf142, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf133, (4, 196, 48), (48, 576, 1), 384), out=buf143)
            del buf133
            del buf142
            buf144 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_11, transpose_12, x_54], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf143, buf144, 37632, stream=raw_stream0)
            assert_size_stride(arg103_1, (192, 192), (192, 1), 'input')
            buf145 = reinterpret_tensor(buf143, (196, 192), (192, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [matmul_11, transpose_12, x_54, x_55], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf144, (196, 192), (192, 1), 0), reinterpret_tensor(arg103_1, (192, 192), (1, 192), 0), out=buf145)
            del arg103_1
            assert_size_stride_grouped((arg94_1, arg104_1, arg106_1, arg107_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf146 = buf121; del buf121  # reuse
            buf150 = reinterpret_tensor(buf144, (1, 196, 192), (37632, 192, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [x_51, mul_14, x_53, x_55, mul_16, x_57, layer_norm_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf146, arg87_1, arg93_1, buf128, arg94_1, arg104_1, buf145, arg106_1, arg107_1, buf150, 196, 192, stream=raw_stream0)
            del arg104_1
            del arg106_1
            del arg107_1
            del arg87_1
            del arg93_1
            del arg94_1
            del buf128
            assert_size_stride(arg108_1, (768, 192), (192, 1), 'input')
            buf151 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_11, x_58], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf150, (196, 192), (192, 1), 0), reinterpret_tensor(arg108_1, (192, 768), (1, 192), 0), out=buf151)
            del arg108_1
            assert_size_stride(arg109_1, (768, ), (1, ), 'input')
            buf152 = reinterpret_tensor(buf151, (1, 196, 768), (150528, 768, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf152, arg109_1, 150528, stream=raw_stream0)
            del arg109_1
            assert_size_stride(arg110_1, (192, 768), (768, 1), 'input')
            buf153 = reinterpret_tensor(buf150, (196, 192), (192, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59, x_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf152, (196, 768), (768, 1), 0), reinterpret_tensor(arg110_1, (768, 192), (1, 768), 0), out=buf153)
            del arg110_1
            del buf152
            assert_size_stride_grouped((arg105_1, arg111_1, arg113_1, arg114_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf157 = reinterpret_tensor(buf145, (1, 196, 192), (37632, 192, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [x_61, mul_17, x_63, layer_norm_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf146, arg105_1, arg111_1, buf153, arg113_1, arg114_1, buf157, 196, 192, stream=raw_stream0)
            del arg113_1
            del arg114_1
            assert_size_stride_grouped((arg116_1, arg115_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf158 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_61, mul_17, x_63, layer_norm_12, linear_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg116_1, reinterpret_tensor(buf157, (196, 192), (192, 1), 0), reinterpret_tensor(arg115_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf158)
            del arg115_1
            del arg116_1
            buf159 = reinterpret_tensor(buf157, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [linear_36, reshape_12, qkv_6, getitem_18, q_6], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf158, buf159, 37632, stream=raw_stream0)
            buf160 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36, reshape_12, qkv_6, getitem_18, q_6, attn_30, k_6, transpose_13], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf159, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf158, (4, 48, 196), (48, 1, 576), 192), out=buf160)
            del buf159
            assert_size_stride_grouped((arg117_1, arg118_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf161 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_30, permute_31, linear_37], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf160, arg117_1, arg118_1, buf161, 153664, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del buf160
            buf162 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf163 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_31, attn_32], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf161, buf162, buf163, 1568, 98, stream=raw_stream0)
            buf164 = buf140; del buf140  # reuse
            buf165 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [attn_31, attn_32], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf162, buf163, buf164, buf165, 196, 4, 2, stream=raw_stream0)
            del buf162
            del buf163
            buf166 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_31, attn_32], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf161, buf164, buf165, buf166, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg119_1, arg120_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf167 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [attn_31, attn_32, permute_33, linear_38], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf166, arg119_1, arg120_1, buf167, 153664, stream=raw_stream0)
            del arg119_1
            del arg120_1
            del buf166
            buf168 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_36, reshape_12, qkv_6, attn_33, matmul_13, v_6], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf167, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf158, (4, 196, 48), (48, 576, 1), 384), out=buf168)
            del buf158
            del buf167
            buf169 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_13, transpose_14, x_64], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf168, buf169, 37632, stream=raw_stream0)
            assert_size_stride(arg121_1, (192, 192), (192, 1), 'input')
            buf170 = reinterpret_tensor(buf168, (196, 192), (192, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [matmul_13, transpose_14, x_64, x_65], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf169, (196, 192), (192, 1), 0), reinterpret_tensor(arg121_1, (192, 192), (1, 192), 0), out=buf170)
            del arg121_1
            assert_size_stride_grouped((arg112_1, arg122_1, arg124_1, arg125_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf171 = buf146; del buf146  # reuse
            buf175 = reinterpret_tensor(buf169, (1, 196, 192), (37632, 192, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [x_61, mul_17, x_63, x_65, mul_19, x_67, layer_norm_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf171, arg105_1, arg111_1, buf153, arg112_1, arg122_1, buf170, arg124_1, arg125_1, buf175, 196, 192, stream=raw_stream0)
            del arg105_1
            del arg111_1
            del arg112_1
            del arg122_1
            del arg124_1
            del arg125_1
            del buf153
            assert_size_stride(arg126_1, (768, 192), (192, 1), 'input')
            buf176 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_13, x_68], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf175, (196, 192), (192, 1), 0), reinterpret_tensor(arg126_1, (192, 768), (1, 192), 0), out=buf176)
            del arg126_1
            assert_size_stride(arg127_1, (768, ), (1, ), 'input')
            buf177 = reinterpret_tensor(buf176, (1, 196, 768), (150528, 768, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [x_68, x_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf177, arg127_1, 150528, stream=raw_stream0)
            del arg127_1
            assert_size_stride(arg128_1, (192, 768), (768, 1), 'input')
            buf178 = reinterpret_tensor(buf175, (196, 192), (192, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [x_68, x_69, x_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf177, (196, 768), (768, 1), 0), reinterpret_tensor(arg128_1, (768, 192), (1, 768), 0), out=buf178)
            del arg128_1
            del buf177
            assert_size_stride_grouped((arg123_1, arg129_1, arg131_1, arg132_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf182 = reinterpret_tensor(buf170, (1, 196, 192), (37632, 192, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [x_71, mul_20, x_73, layer_norm_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf171, arg123_1, arg129_1, buf178, arg131_1, arg132_1, buf182, 196, 192, stream=raw_stream0)
            del arg131_1
            del arg132_1
            assert_size_stride_grouped((arg134_1, arg133_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf183 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_71, mul_20, x_73, layer_norm_14, linear_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg134_1, reinterpret_tensor(buf182, (196, 192), (192, 1), 0), reinterpret_tensor(arg133_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf183)
            del arg133_1
            del arg134_1
            buf184 = reinterpret_tensor(buf182, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [linear_42, reshape_14, qkv_7, getitem_21, q_7], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf183, buf184, 37632, stream=raw_stream0)
            buf185 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_42, reshape_14, qkv_7, getitem_21, q_7, attn_35, k_7, transpose_15], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf184, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf183, (4, 48, 196), (48, 1, 576), 192), out=buf185)
            del buf184
            assert_size_stride_grouped((arg135_1, arg136_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf186 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_35, permute_36, linear_43], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf185, arg135_1, arg136_1, buf186, 153664, stream=raw_stream0)
            del arg135_1
            del arg136_1
            del buf185
            buf187 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf188 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_36, attn_37], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf186, buf187, buf188, 1568, 98, stream=raw_stream0)
            buf189 = buf165; del buf165  # reuse
            buf190 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [attn_36, attn_37], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf187, buf188, buf189, buf190, 196, 4, 2, stream=raw_stream0)
            del buf187
            del buf188
            buf191 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_36, attn_37], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf186, buf189, buf190, buf191, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg137_1, arg138_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf192 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [attn_36, attn_37, permute_38, linear_44], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf191, arg137_1, arg138_1, buf192, 153664, stream=raw_stream0)
            del arg137_1
            del arg138_1
            del buf191
            buf193 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_42, reshape_14, qkv_7, attn_38, matmul_15, v_7], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf192, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf183, (4, 196, 48), (48, 576, 1), 384), out=buf193)
            del buf183
            del buf192
            buf194 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_15, transpose_16, x_74], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf193, buf194, 37632, stream=raw_stream0)
            assert_size_stride(arg139_1, (192, 192), (192, 1), 'input')
            buf195 = reinterpret_tensor(buf193, (196, 192), (192, 1), 0); del buf193  # reuse
            # Topologically Sorted Source Nodes: [matmul_15, transpose_16, x_74, x_75], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf194, (196, 192), (192, 1), 0), reinterpret_tensor(arg139_1, (192, 192), (1, 192), 0), out=buf195)
            del arg139_1
            assert_size_stride_grouped((arg130_1, arg140_1, arg142_1, arg143_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf196 = buf171; del buf171  # reuse
            buf200 = reinterpret_tensor(buf194, (1, 196, 192), (37632, 192, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [x_71, mul_20, x_73, x_75, mul_22, x_77, layer_norm_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf196, arg123_1, arg129_1, buf178, arg130_1, arg140_1, buf195, arg142_1, arg143_1, buf200, 196, 192, stream=raw_stream0)
            del arg123_1
            del arg129_1
            del arg130_1
            del arg140_1
            del arg142_1
            del arg143_1
            del buf178
            assert_size_stride(arg144_1, (768, 192), (192, 1), 'input')
            buf201 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_15, x_78], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf200, (196, 192), (192, 1), 0), reinterpret_tensor(arg144_1, (192, 768), (1, 192), 0), out=buf201)
            del arg144_1
            assert_size_stride(arg145_1, (768, ), (1, ), 'input')
            buf202 = reinterpret_tensor(buf201, (1, 196, 768), (150528, 768, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [x_78, x_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf202, arg145_1, 150528, stream=raw_stream0)
            del arg145_1
            assert_size_stride(arg146_1, (192, 768), (768, 1), 'input')
            buf203 = reinterpret_tensor(buf200, (196, 192), (192, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [x_78, x_79, x_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf202, (196, 768), (768, 1), 0), reinterpret_tensor(arg146_1, (768, 192), (1, 768), 0), out=buf203)
            del arg146_1
            del buf202
            assert_size_stride_grouped((arg141_1, arg147_1, arg149_1, arg150_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf207 = reinterpret_tensor(buf195, (1, 196, 192), (37632, 192, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [x_81, mul_23, x_83, layer_norm_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf196, arg141_1, arg147_1, buf203, arg149_1, arg150_1, buf207, 196, 192, stream=raw_stream0)
            del arg149_1
            del arg150_1
            assert_size_stride_grouped((arg152_1, arg151_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf208 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_81, mul_23, x_83, layer_norm_16, linear_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg152_1, reinterpret_tensor(buf207, (196, 192), (192, 1), 0), reinterpret_tensor(arg151_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf208)
            del arg151_1
            del arg152_1
            buf209 = reinterpret_tensor(buf207, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [linear_48, reshape_16, qkv_8, getitem_24, q_8], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf208, buf209, 37632, stream=raw_stream0)
            buf210 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_48, reshape_16, qkv_8, getitem_24, q_8, attn_40, k_8, transpose_17], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf209, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf208, (4, 48, 196), (48, 1, 576), 192), out=buf210)
            del buf209
            assert_size_stride_grouped((arg153_1, arg154_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf211 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_40, permute_41, linear_49], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf210, arg153_1, arg154_1, buf211, 153664, stream=raw_stream0)
            del arg153_1
            del arg154_1
            del buf210
            buf212 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf213 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_41, attn_42], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf211, buf212, buf213, 1568, 98, stream=raw_stream0)
            buf214 = buf190; del buf190  # reuse
            buf215 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [attn_41, attn_42], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf212, buf213, buf214, buf215, 196, 4, 2, stream=raw_stream0)
            del buf212
            del buf213
            buf216 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_41, attn_42], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf211, buf214, buf215, buf216, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg155_1, arg156_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf217 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [attn_41, attn_42, permute_43, linear_50], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf216, arg155_1, arg156_1, buf217, 153664, stream=raw_stream0)
            del arg155_1
            del arg156_1
            del buf216
            buf218 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_48, reshape_16, qkv_8, attn_43, matmul_17, v_8], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf217, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf208, (4, 196, 48), (48, 576, 1), 384), out=buf218)
            del buf208
            del buf217
            buf219 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_17, transpose_18, x_84], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf218, buf219, 37632, stream=raw_stream0)
            assert_size_stride(arg157_1, (192, 192), (192, 1), 'input')
            buf220 = reinterpret_tensor(buf218, (196, 192), (192, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [matmul_17, transpose_18, x_84, x_85], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf219, (196, 192), (192, 1), 0), reinterpret_tensor(arg157_1, (192, 192), (1, 192), 0), out=buf220)
            del arg157_1
            assert_size_stride_grouped((arg148_1, arg158_1, arg160_1, arg161_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf221 = buf196; del buf196  # reuse
            buf225 = reinterpret_tensor(buf219, (1, 196, 192), (37632, 192, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [x_81, mul_23, x_83, x_85, mul_25, x_87, layer_norm_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf221, arg141_1, arg147_1, buf203, arg148_1, arg158_1, buf220, arg160_1, arg161_1, buf225, 196, 192, stream=raw_stream0)
            del arg141_1
            del arg147_1
            del arg148_1
            del arg158_1
            del arg160_1
            del arg161_1
            del buf203
            assert_size_stride(arg162_1, (768, 192), (192, 1), 'input')
            buf226 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_17, x_88], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf225, (196, 192), (192, 1), 0), reinterpret_tensor(arg162_1, (192, 768), (1, 192), 0), out=buf226)
            del arg162_1
            assert_size_stride(arg163_1, (768, ), (1, ), 'input')
            buf227 = reinterpret_tensor(buf226, (1, 196, 768), (150528, 768, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [x_88, x_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf227, arg163_1, 150528, stream=raw_stream0)
            del arg163_1
            assert_size_stride(arg164_1, (192, 768), (768, 1), 'input')
            buf228 = reinterpret_tensor(buf225, (196, 192), (192, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [x_88, x_89, x_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf227, (196, 768), (768, 1), 0), reinterpret_tensor(arg164_1, (768, 192), (1, 768), 0), out=buf228)
            del arg164_1
            del buf227
            assert_size_stride_grouped((arg159_1, arg165_1, arg167_1, arg168_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf232 = reinterpret_tensor(buf220, (1, 196, 192), (37632, 192, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [x_91, mul_26, x_93, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf221, arg159_1, arg165_1, buf228, arg167_1, arg168_1, buf232, 196, 192, stream=raw_stream0)
            del arg167_1
            del arg168_1
            assert_size_stride_grouped((arg170_1, arg169_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf233 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_91, mul_26, x_93, layer_norm_18, linear_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg170_1, reinterpret_tensor(buf232, (196, 192), (192, 1), 0), reinterpret_tensor(arg169_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf233)
            del arg169_1
            del arg170_1
            buf234 = reinterpret_tensor(buf232, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [linear_54, reshape_18, qkv_9, getitem_27, q_9], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf233, buf234, 37632, stream=raw_stream0)
            buf235 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54, reshape_18, qkv_9, getitem_27, q_9, attn_45, k_9, transpose_19], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf234, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf233, (4, 48, 196), (48, 1, 576), 192), out=buf235)
            del buf234
            assert_size_stride_grouped((arg171_1, arg172_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf236 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_45, permute_46, linear_55], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf235, arg171_1, arg172_1, buf236, 153664, stream=raw_stream0)
            del arg171_1
            del arg172_1
            del buf235
            buf237 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf238 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_46, attn_47], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf236, buf237, buf238, 1568, 98, stream=raw_stream0)
            buf239 = buf215; del buf215  # reuse
            buf240 = buf214; del buf214  # reuse
            # Topologically Sorted Source Nodes: [attn_46, attn_47], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf237, buf238, buf239, buf240, 196, 4, 2, stream=raw_stream0)
            del buf237
            del buf238
            buf241 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_46, attn_47], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf236, buf239, buf240, buf241, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg173_1, arg174_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf242 = buf236; del buf236  # reuse
            # Topologically Sorted Source Nodes: [attn_46, attn_47, permute_48, linear_56], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf241, arg173_1, arg174_1, buf242, 153664, stream=raw_stream0)
            del arg173_1
            del arg174_1
            del buf241
            buf243 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_54, reshape_18, qkv_9, attn_48, matmul_19, v_9], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf242, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf233, (4, 196, 48), (48, 576, 1), 384), out=buf243)
            del buf233
            del buf242
            buf244 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_19, transpose_20, x_94], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf243, buf244, 37632, stream=raw_stream0)
            assert_size_stride(arg175_1, (192, 192), (192, 1), 'input')
            buf245 = reinterpret_tensor(buf243, (196, 192), (192, 1), 0); del buf243  # reuse
            # Topologically Sorted Source Nodes: [matmul_19, transpose_20, x_94, x_95], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf244, (196, 192), (192, 1), 0), reinterpret_tensor(arg175_1, (192, 192), (1, 192), 0), out=buf245)
            del arg175_1
            assert_size_stride_grouped((arg166_1, arg176_1, arg178_1, arg179_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf246 = buf221; del buf221  # reuse
            buf250 = reinterpret_tensor(buf244, (1, 196, 192), (37632, 192, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [x_91, mul_26, x_93, x_95, mul_28, x_97, layer_norm_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf246, arg159_1, arg165_1, buf228, arg166_1, arg176_1, buf245, arg178_1, arg179_1, buf250, 196, 192, stream=raw_stream0)
            del arg159_1
            del arg165_1
            del arg166_1
            del arg176_1
            del arg178_1
            del arg179_1
            del buf228
            assert_size_stride(arg180_1, (768, 192), (192, 1), 'input')
            buf251 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_19, x_98], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf250, (196, 192), (192, 1), 0), reinterpret_tensor(arg180_1, (192, 768), (1, 192), 0), out=buf251)
            del arg180_1
            assert_size_stride(arg181_1, (768, ), (1, ), 'input')
            buf252 = reinterpret_tensor(buf251, (1, 196, 768), (150528, 768, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [x_98, x_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf252, arg181_1, 150528, stream=raw_stream0)
            del arg181_1
            assert_size_stride(arg182_1, (192, 768), (768, 1), 'input')
            buf253 = reinterpret_tensor(buf250, (196, 192), (192, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [x_98, x_99, x_101], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf252, (196, 768), (768, 1), 0), reinterpret_tensor(arg182_1, (768, 192), (1, 768), 0), out=buf253)
            del arg182_1
            del buf252
            assert_size_stride_grouped((arg177_1, arg183_1, arg185_1, arg186_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf257 = reinterpret_tensor(buf245, (1, 196, 192), (37632, 192, 1), 0); del buf245  # reuse
            # Topologically Sorted Source Nodes: [x_101, mul_29, x_103, layer_norm_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf246, arg177_1, arg183_1, buf253, arg185_1, arg186_1, buf257, 196, 192, stream=raw_stream0)
            del arg185_1
            del arg186_1
            assert_size_stride_grouped((arg188_1, arg187_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf258 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_101, mul_29, x_103, layer_norm_20, linear_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg188_1, reinterpret_tensor(buf257, (196, 192), (192, 1), 0), reinterpret_tensor(arg187_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf258)
            del arg187_1
            del arg188_1
            buf259 = reinterpret_tensor(buf257, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [linear_60, reshape_20, qkv_10, getitem_30, q_10], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf258, buf259, 37632, stream=raw_stream0)
            buf260 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_60, reshape_20, qkv_10, getitem_30, q_10, attn_50, k_10, transpose_21], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf259, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf258, (4, 48, 196), (48, 1, 576), 192), out=buf260)
            del buf259
            assert_size_stride_grouped((arg189_1, arg190_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf261 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_50, permute_51, linear_61], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf260, arg189_1, arg190_1, buf261, 153664, stream=raw_stream0)
            del arg189_1
            del arg190_1
            del buf260
            buf262 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf263 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_51, attn_52], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf261, buf262, buf263, 1568, 98, stream=raw_stream0)
            buf264 = buf240; del buf240  # reuse
            buf265 = buf239; del buf239  # reuse
            # Topologically Sorted Source Nodes: [attn_51, attn_52], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf262, buf263, buf264, buf265, 196, 4, 2, stream=raw_stream0)
            del buf262
            del buf263
            buf266 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_51, attn_52], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf261, buf264, buf265, buf266, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg191_1, arg192_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf267 = buf261; del buf261  # reuse
            # Topologically Sorted Source Nodes: [attn_51, attn_52, permute_53, linear_62], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf266, arg191_1, arg192_1, buf267, 153664, stream=raw_stream0)
            del arg191_1
            del arg192_1
            del buf266
            buf268 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_60, reshape_20, qkv_10, attn_53, matmul_21, v_10], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf267, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf258, (4, 196, 48), (48, 576, 1), 384), out=buf268)
            del buf258
            del buf267
            buf269 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_21, transpose_22, x_104], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf268, buf269, 37632, stream=raw_stream0)
            assert_size_stride(arg193_1, (192, 192), (192, 1), 'input')
            buf270 = reinterpret_tensor(buf268, (196, 192), (192, 1), 0); del buf268  # reuse
            # Topologically Sorted Source Nodes: [matmul_21, transpose_22, x_104, x_105], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf269, (196, 192), (192, 1), 0), reinterpret_tensor(arg193_1, (192, 192), (1, 192), 0), out=buf270)
            del arg193_1
            assert_size_stride_grouped((arg184_1, arg194_1, arg196_1, arg197_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf271 = buf246; del buf246  # reuse
            buf275 = reinterpret_tensor(buf269, (1, 196, 192), (37632, 192, 1), 0); del buf269  # reuse
            # Topologically Sorted Source Nodes: [x_101, mul_29, x_103, x_105, mul_31, x_107, layer_norm_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf271, arg177_1, arg183_1, buf253, arg184_1, arg194_1, buf270, arg196_1, arg197_1, buf275, 196, 192, stream=raw_stream0)
            del arg177_1
            del arg183_1
            del arg184_1
            del arg194_1
            del arg196_1
            del arg197_1
            del buf253
            assert_size_stride(arg198_1, (768, 192), (192, 1), 'input')
            buf276 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_21, x_108], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf275, (196, 192), (192, 1), 0), reinterpret_tensor(arg198_1, (192, 768), (1, 192), 0), out=buf276)
            del arg198_1
            assert_size_stride(arg199_1, (768, ), (1, ), 'input')
            buf277 = reinterpret_tensor(buf276, (1, 196, 768), (150528, 768, 1), 0); del buf276  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf277, arg199_1, 150528, stream=raw_stream0)
            del arg199_1
            assert_size_stride(arg200_1, (192, 768), (768, 1), 'input')
            buf278 = reinterpret_tensor(buf275, (196, 192), (192, 1), 0); del buf275  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_109, x_111], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf277, (196, 768), (768, 1), 0), reinterpret_tensor(arg200_1, (768, 192), (1, 768), 0), out=buf278)
            del arg200_1
            del buf277
            assert_size_stride_grouped((arg195_1, arg201_1, arg203_1, arg204_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf282 = reinterpret_tensor(buf270, (1, 196, 192), (37632, 192, 1), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [x_111, mul_32, x_113, layer_norm_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf271, arg195_1, arg201_1, buf278, arg203_1, arg204_1, buf282, 196, 192, stream=raw_stream0)
            del arg203_1
            del arg204_1
            assert_size_stride_grouped((arg206_1, arg205_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf283 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_111, mul_32, x_113, layer_norm_22, linear_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg206_1, reinterpret_tensor(buf282, (196, 192), (192, 1), 0), reinterpret_tensor(arg205_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf283)
            del arg205_1
            del arg206_1
            buf284 = reinterpret_tensor(buf282, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [linear_66, reshape_22, qkv_11, getitem_33, q_11], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf283, buf284, 37632, stream=raw_stream0)
            buf285 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_66, reshape_22, qkv_11, getitem_33, q_11, attn_55, k_11, transpose_23], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf284, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf283, (4, 48, 196), (48, 1, 576), 192), out=buf285)
            del buf284
            assert_size_stride_grouped((arg207_1, arg208_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf286 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_55, permute_56, linear_67], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf285, arg207_1, arg208_1, buf286, 153664, stream=raw_stream0)
            del arg207_1
            del arg208_1
            del buf285
            buf287 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf288 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_56, attn_57], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf286, buf287, buf288, 1568, 98, stream=raw_stream0)
            buf289 = buf265; del buf265  # reuse
            buf290 = buf264; del buf264  # reuse
            # Topologically Sorted Source Nodes: [attn_56, attn_57], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf287, buf288, buf289, buf290, 196, 4, 2, stream=raw_stream0)
            del buf287
            del buf288
            buf291 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_56, attn_57], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf286, buf289, buf290, buf291, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg209_1, arg210_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf292 = buf286; del buf286  # reuse
            # Topologically Sorted Source Nodes: [attn_56, attn_57, permute_58, linear_68], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf291, arg209_1, arg210_1, buf292, 153664, stream=raw_stream0)
            del arg209_1
            del arg210_1
            del buf291
            buf293 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_66, reshape_22, qkv_11, attn_58, matmul_23, v_11], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf292, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf283, (4, 196, 48), (48, 576, 1), 384), out=buf293)
            del buf283
            del buf292
            buf294 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_23, transpose_24, x_114], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf293, buf294, 37632, stream=raw_stream0)
            assert_size_stride(arg211_1, (192, 192), (192, 1), 'input')
            buf295 = reinterpret_tensor(buf293, (196, 192), (192, 1), 0); del buf293  # reuse
            # Topologically Sorted Source Nodes: [matmul_23, transpose_24, x_114, x_115], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf294, (196, 192), (192, 1), 0), reinterpret_tensor(arg211_1, (192, 192), (1, 192), 0), out=buf295)
            del arg211_1
            assert_size_stride_grouped((arg202_1, arg212_1, arg214_1, arg215_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf296 = buf271; del buf271  # reuse
            buf300 = reinterpret_tensor(buf294, (1, 196, 192), (37632, 192, 1), 0); del buf294  # reuse
            # Topologically Sorted Source Nodes: [x_111, mul_32, x_113, x_115, mul_34, x_117, layer_norm_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf296, arg195_1, arg201_1, buf278, arg202_1, arg212_1, buf295, arg214_1, arg215_1, buf300, 196, 192, stream=raw_stream0)
            del arg195_1
            del arg201_1
            del arg202_1
            del arg212_1
            del arg214_1
            del arg215_1
            del buf278
            assert_size_stride(arg216_1, (768, 192), (192, 1), 'input')
            buf301 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_23, x_118], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf300, (196, 192), (192, 1), 0), reinterpret_tensor(arg216_1, (192, 768), (1, 192), 0), out=buf301)
            del arg216_1
            assert_size_stride(arg217_1, (768, ), (1, ), 'input')
            buf302 = reinterpret_tensor(buf301, (1, 196, 768), (150528, 768, 1), 0); del buf301  # reuse
            # Topologically Sorted Source Nodes: [x_118, x_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf302, arg217_1, 150528, stream=raw_stream0)
            del arg217_1
            assert_size_stride(arg218_1, (192, 768), (768, 1), 'input')
            buf303 = reinterpret_tensor(buf300, (196, 192), (192, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [x_118, x_119, x_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf302, (196, 768), (768, 1), 0), reinterpret_tensor(arg218_1, (768, 192), (1, 768), 0), out=buf303)
            del arg218_1
            del buf302
            assert_size_stride_grouped((arg213_1, arg219_1, arg221_1, arg222_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf307 = reinterpret_tensor(buf295, (1, 196, 192), (37632, 192, 1), 0); del buf295  # reuse
            # Topologically Sorted Source Nodes: [x_121, mul_35, x_123, layer_norm_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf296, arg213_1, arg219_1, buf303, arg221_1, arg222_1, buf307, 196, 192, stream=raw_stream0)
            del arg221_1
            del arg222_1
            assert_size_stride_grouped((arg224_1, arg223_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf308 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_121, mul_35, x_123, layer_norm_24, linear_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg224_1, reinterpret_tensor(buf307, (196, 192), (192, 1), 0), reinterpret_tensor(arg223_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf308)
            del arg223_1
            del arg224_1
            buf309 = reinterpret_tensor(buf307, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf307  # reuse
            # Topologically Sorted Source Nodes: [linear_72, reshape_24, qkv_12, getitem_36, q_12], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf308, buf309, 37632, stream=raw_stream0)
            buf310 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_72, reshape_24, qkv_12, getitem_36, q_12, attn_60, k_12, transpose_25], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf309, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf308, (4, 48, 196), (48, 1, 576), 192), out=buf310)
            del buf309
            assert_size_stride_grouped((arg225_1, arg226_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf311 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_60, permute_61, linear_73], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf310, arg225_1, arg226_1, buf311, 153664, stream=raw_stream0)
            del arg225_1
            del arg226_1
            del buf310
            buf312 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf313 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_61, attn_62], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf311, buf312, buf313, 1568, 98, stream=raw_stream0)
            buf314 = buf290; del buf290  # reuse
            buf315 = buf289; del buf289  # reuse
            # Topologically Sorted Source Nodes: [attn_61, attn_62], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf312, buf313, buf314, buf315, 196, 4, 2, stream=raw_stream0)
            del buf312
            del buf313
            buf316 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_61, attn_62], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf311, buf314, buf315, buf316, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg227_1, arg228_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf317 = buf311; del buf311  # reuse
            # Topologically Sorted Source Nodes: [attn_61, attn_62, permute_63, linear_74], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf316, arg227_1, arg228_1, buf317, 153664, stream=raw_stream0)
            del arg227_1
            del arg228_1
            del buf316
            buf318 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_72, reshape_24, qkv_12, attn_63, matmul_25, v_12], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf317, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf308, (4, 196, 48), (48, 576, 1), 384), out=buf318)
            del buf308
            del buf317
            buf319 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_25, transpose_26, x_124], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf318, buf319, 37632, stream=raw_stream0)
            assert_size_stride(arg229_1, (192, 192), (192, 1), 'input')
            buf320 = reinterpret_tensor(buf318, (196, 192), (192, 1), 0); del buf318  # reuse
            # Topologically Sorted Source Nodes: [matmul_25, transpose_26, x_124, x_125], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf319, (196, 192), (192, 1), 0), reinterpret_tensor(arg229_1, (192, 192), (1, 192), 0), out=buf320)
            del arg229_1
            assert_size_stride_grouped((arg220_1, arg230_1, arg232_1, arg233_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf321 = buf296; del buf296  # reuse
            buf325 = reinterpret_tensor(buf319, (1, 196, 192), (37632, 192, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [x_121, mul_35, x_123, x_125, mul_37, x_127, layer_norm_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf321, arg213_1, arg219_1, buf303, arg220_1, arg230_1, buf320, arg232_1, arg233_1, buf325, 196, 192, stream=raw_stream0)
            del arg213_1
            del arg219_1
            del arg220_1
            del arg230_1
            del arg232_1
            del arg233_1
            del buf303
            assert_size_stride(arg234_1, (768, 192), (192, 1), 'input')
            buf326 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_25, x_128], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf325, (196, 192), (192, 1), 0), reinterpret_tensor(arg234_1, (192, 768), (1, 192), 0), out=buf326)
            del arg234_1
            assert_size_stride(arg235_1, (768, ), (1, ), 'input')
            buf327 = reinterpret_tensor(buf326, (1, 196, 768), (150528, 768, 1), 0); del buf326  # reuse
            # Topologically Sorted Source Nodes: [x_128, x_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf327, arg235_1, 150528, stream=raw_stream0)
            del arg235_1
            assert_size_stride(arg236_1, (192, 768), (768, 1), 'input')
            buf328 = reinterpret_tensor(buf325, (196, 192), (192, 1), 0); del buf325  # reuse
            # Topologically Sorted Source Nodes: [x_128, x_129, x_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf327, (196, 768), (768, 1), 0), reinterpret_tensor(arg236_1, (768, 192), (1, 768), 0), out=buf328)
            del arg236_1
            del buf327
            assert_size_stride_grouped((arg231_1, arg237_1, arg239_1, arg240_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf332 = reinterpret_tensor(buf320, (1, 196, 192), (37632, 192, 1), 0); del buf320  # reuse
            # Topologically Sorted Source Nodes: [x_131, mul_38, x_133, layer_norm_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf321, arg231_1, arg237_1, buf328, arg239_1, arg240_1, buf332, 196, 192, stream=raw_stream0)
            del arg239_1
            del arg240_1
            assert_size_stride_grouped((arg242_1, arg241_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf333 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_131, mul_38, x_133, layer_norm_26, linear_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg242_1, reinterpret_tensor(buf332, (196, 192), (192, 1), 0), reinterpret_tensor(arg241_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf333)
            del arg241_1
            del arg242_1
            buf334 = reinterpret_tensor(buf332, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf332  # reuse
            # Topologically Sorted Source Nodes: [linear_78, reshape_26, qkv_13, getitem_39, q_13], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf333, buf334, 37632, stream=raw_stream0)
            buf335 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_78, reshape_26, qkv_13, getitem_39, q_13, attn_65, k_13, transpose_27], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf334, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf333, (4, 48, 196), (48, 1, 576), 192), out=buf335)
            del buf334
            assert_size_stride_grouped((arg243_1, arg244_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf336 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_65, permute_66, linear_79], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf335, arg243_1, arg244_1, buf336, 153664, stream=raw_stream0)
            del arg243_1
            del arg244_1
            del buf335
            buf337 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf338 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_66, attn_67], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf336, buf337, buf338, 1568, 98, stream=raw_stream0)
            buf339 = buf315; del buf315  # reuse
            buf340 = buf314; del buf314  # reuse
            # Topologically Sorted Source Nodes: [attn_66, attn_67], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf337, buf338, buf339, buf340, 196, 4, 2, stream=raw_stream0)
            del buf337
            del buf338
            buf341 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_66, attn_67], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf336, buf339, buf340, buf341, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg245_1, arg246_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf342 = buf336; del buf336  # reuse
            # Topologically Sorted Source Nodes: [attn_66, attn_67, permute_68, linear_80], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf341, arg245_1, arg246_1, buf342, 153664, stream=raw_stream0)
            del arg245_1
            del arg246_1
            del buf341
            buf343 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_78, reshape_26, qkv_13, attn_68, matmul_27, v_13], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf342, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf333, (4, 196, 48), (48, 576, 1), 384), out=buf343)
            del buf333
            del buf342
            buf344 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_27, transpose_28, x_134], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf343, buf344, 37632, stream=raw_stream0)
            assert_size_stride(arg247_1, (192, 192), (192, 1), 'input')
            buf345 = reinterpret_tensor(buf343, (196, 192), (192, 1), 0); del buf343  # reuse
            # Topologically Sorted Source Nodes: [matmul_27, transpose_28, x_134, x_135], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf344, (196, 192), (192, 1), 0), reinterpret_tensor(arg247_1, (192, 192), (1, 192), 0), out=buf345)
            del arg247_1
            assert_size_stride_grouped((arg238_1, arg248_1, arg250_1, arg251_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf346 = buf321; del buf321  # reuse
            buf350 = reinterpret_tensor(buf344, (1, 196, 192), (37632, 192, 1), 0); del buf344  # reuse
            # Topologically Sorted Source Nodes: [x_131, mul_38, x_133, x_135, mul_40, x_137, layer_norm_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf346, arg231_1, arg237_1, buf328, arg238_1, arg248_1, buf345, arg250_1, arg251_1, buf350, 196, 192, stream=raw_stream0)
            del arg231_1
            del arg237_1
            del arg238_1
            del arg248_1
            del arg250_1
            del arg251_1
            del buf328
            assert_size_stride(arg252_1, (768, 192), (192, 1), 'input')
            buf351 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_27, x_138], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf350, (196, 192), (192, 1), 0), reinterpret_tensor(arg252_1, (192, 768), (1, 192), 0), out=buf351)
            del arg252_1
            assert_size_stride(arg253_1, (768, ), (1, ), 'input')
            buf352 = reinterpret_tensor(buf351, (1, 196, 768), (150528, 768, 1), 0); del buf351  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf352, arg253_1, 150528, stream=raw_stream0)
            del arg253_1
            assert_size_stride(arg254_1, (192, 768), (768, 1), 'input')
            buf353 = reinterpret_tensor(buf350, (196, 192), (192, 1), 0); del buf350  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139, x_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf352, (196, 768), (768, 1), 0), reinterpret_tensor(arg254_1, (768, 192), (1, 768), 0), out=buf353)
            del arg254_1
            del buf352
            assert_size_stride_grouped((arg249_1, arg255_1, arg257_1, arg258_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf357 = reinterpret_tensor(buf345, (1, 196, 192), (37632, 192, 1), 0); del buf345  # reuse
            # Topologically Sorted Source Nodes: [x_141, mul_41, x_143, layer_norm_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf346, arg249_1, arg255_1, buf353, arg257_1, arg258_1, buf357, 196, 192, stream=raw_stream0)
            del arg257_1
            del arg258_1
            assert_size_stride_grouped((arg260_1, arg259_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf358 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_141, mul_41, x_143, layer_norm_28, linear_84], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg260_1, reinterpret_tensor(buf357, (196, 192), (192, 1), 0), reinterpret_tensor(arg259_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf358)
            del arg259_1
            del arg260_1
            buf359 = reinterpret_tensor(buf357, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf357  # reuse
            # Topologically Sorted Source Nodes: [linear_84, reshape_28, qkv_14, getitem_42, q_14], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf358, buf359, 37632, stream=raw_stream0)
            buf360 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_84, reshape_28, qkv_14, getitem_42, q_14, attn_70, k_14, transpose_29], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf359, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf358, (4, 48, 196), (48, 1, 576), 192), out=buf360)
            del buf359
            assert_size_stride_grouped((arg261_1, arg262_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf361 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_70, permute_71, linear_85], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf360, arg261_1, arg262_1, buf361, 153664, stream=raw_stream0)
            del arg261_1
            del arg262_1
            del buf360
            buf362 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf363 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_71, attn_72], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf361, buf362, buf363, 1568, 98, stream=raw_stream0)
            buf364 = buf340; del buf340  # reuse
            buf365 = buf339; del buf339  # reuse
            # Topologically Sorted Source Nodes: [attn_71, attn_72], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf362, buf363, buf364, buf365, 196, 4, 2, stream=raw_stream0)
            del buf362
            del buf363
            buf366 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_71, attn_72], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf361, buf364, buf365, buf366, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg263_1, arg264_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf367 = buf361; del buf361  # reuse
            # Topologically Sorted Source Nodes: [attn_71, attn_72, permute_73, linear_86], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf366, arg263_1, arg264_1, buf367, 153664, stream=raw_stream0)
            del arg263_1
            del arg264_1
            del buf366
            buf368 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_84, reshape_28, qkv_14, attn_73, matmul_29, v_14], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf367, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf358, (4, 196, 48), (48, 576, 1), 384), out=buf368)
            del buf358
            del buf367
            buf369 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_29, transpose_30, x_144], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf368, buf369, 37632, stream=raw_stream0)
            assert_size_stride(arg265_1, (192, 192), (192, 1), 'input')
            buf370 = reinterpret_tensor(buf368, (196, 192), (192, 1), 0); del buf368  # reuse
            # Topologically Sorted Source Nodes: [matmul_29, transpose_30, x_144, x_145], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf369, (196, 192), (192, 1), 0), reinterpret_tensor(arg265_1, (192, 192), (1, 192), 0), out=buf370)
            del arg265_1
            assert_size_stride_grouped((arg256_1, arg266_1, arg268_1, arg269_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf371 = buf346; del buf346  # reuse
            buf375 = reinterpret_tensor(buf369, (1, 196, 192), (37632, 192, 1), 0); del buf369  # reuse
            # Topologically Sorted Source Nodes: [x_141, mul_41, x_143, x_145, mul_43, x_147, layer_norm_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf371, arg249_1, arg255_1, buf353, arg256_1, arg266_1, buf370, arg268_1, arg269_1, buf375, 196, 192, stream=raw_stream0)
            del arg249_1
            del arg255_1
            del arg256_1
            del arg266_1
            del arg268_1
            del arg269_1
            del buf353
            assert_size_stride(arg270_1, (768, 192), (192, 1), 'input')
            buf376 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_29, x_148], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf375, (196, 192), (192, 1), 0), reinterpret_tensor(arg270_1, (192, 768), (1, 192), 0), out=buf376)
            del arg270_1
            assert_size_stride(arg271_1, (768, ), (1, ), 'input')
            buf377 = reinterpret_tensor(buf376, (1, 196, 768), (150528, 768, 1), 0); del buf376  # reuse
            # Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf377, arg271_1, 150528, stream=raw_stream0)
            del arg271_1
            assert_size_stride(arg272_1, (192, 768), (768, 1), 'input')
            buf378 = reinterpret_tensor(buf375, (196, 192), (192, 1), 0); del buf375  # reuse
            # Topologically Sorted Source Nodes: [x_148, x_149, x_151], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf377, (196, 768), (768, 1), 0), reinterpret_tensor(arg272_1, (768, 192), (1, 768), 0), out=buf378)
            del arg272_1
            del buf377
            assert_size_stride_grouped((arg267_1, arg273_1, arg275_1, arg276_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf382 = reinterpret_tensor(buf370, (1, 196, 192), (37632, 192, 1), 0); del buf370  # reuse
            # Topologically Sorted Source Nodes: [x_151, mul_44, x_153, layer_norm_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf371, arg267_1, arg273_1, buf378, arg275_1, arg276_1, buf382, 196, 192, stream=raw_stream0)
            del arg275_1
            del arg276_1
            assert_size_stride_grouped((arg278_1, arg277_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf383 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_151, mul_44, x_153, layer_norm_30, linear_90], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg278_1, reinterpret_tensor(buf382, (196, 192), (192, 1), 0), reinterpret_tensor(arg277_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf383)
            del arg277_1
            del arg278_1
            buf384 = reinterpret_tensor(buf382, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf382  # reuse
            # Topologically Sorted Source Nodes: [linear_90, reshape_30, qkv_15, getitem_45, q_15], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf383, buf384, 37632, stream=raw_stream0)
            buf385 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_90, reshape_30, qkv_15, getitem_45, q_15, attn_75, k_15, transpose_31], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf384, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf383, (4, 48, 196), (48, 1, 576), 192), out=buf385)
            del buf384
            assert_size_stride_grouped((arg279_1, arg280_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf386 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_75, permute_76, linear_91], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf385, arg279_1, arg280_1, buf386, 153664, stream=raw_stream0)
            del arg279_1
            del arg280_1
            del buf385
            buf387 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf388 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_76, attn_77], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf386, buf387, buf388, 1568, 98, stream=raw_stream0)
            buf389 = buf365; del buf365  # reuse
            buf390 = buf364; del buf364  # reuse
            # Topologically Sorted Source Nodes: [attn_76, attn_77], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf387, buf388, buf389, buf390, 196, 4, 2, stream=raw_stream0)
            del buf387
            del buf388
            buf391 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_76, attn_77], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf386, buf389, buf390, buf391, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg281_1, arg282_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf392 = buf386; del buf386  # reuse
            # Topologically Sorted Source Nodes: [attn_76, attn_77, permute_78, linear_92], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf391, arg281_1, arg282_1, buf392, 153664, stream=raw_stream0)
            del arg281_1
            del arg282_1
            del buf391
            buf393 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_90, reshape_30, qkv_15, attn_78, matmul_31, v_15], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf392, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf383, (4, 196, 48), (48, 576, 1), 384), out=buf393)
            del buf383
            del buf392
            buf394 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_31, transpose_32, x_154], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf393, buf394, 37632, stream=raw_stream0)
            assert_size_stride(arg283_1, (192, 192), (192, 1), 'input')
            buf395 = reinterpret_tensor(buf393, (196, 192), (192, 1), 0); del buf393  # reuse
            # Topologically Sorted Source Nodes: [matmul_31, transpose_32, x_154, x_155], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf394, (196, 192), (192, 1), 0), reinterpret_tensor(arg283_1, (192, 192), (1, 192), 0), out=buf395)
            del arg283_1
            assert_size_stride_grouped((arg274_1, arg284_1, arg286_1, arg287_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf396 = buf371; del buf371  # reuse
            buf400 = reinterpret_tensor(buf394, (1, 196, 192), (37632, 192, 1), 0); del buf394  # reuse
            # Topologically Sorted Source Nodes: [x_151, mul_44, x_153, x_155, mul_46, x_157, layer_norm_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf396, arg267_1, arg273_1, buf378, arg274_1, arg284_1, buf395, arg286_1, arg287_1, buf400, 196, 192, stream=raw_stream0)
            del arg267_1
            del arg273_1
            del arg274_1
            del arg284_1
            del arg286_1
            del arg287_1
            del buf378
            assert_size_stride(arg288_1, (768, 192), (192, 1), 'input')
            buf401 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_31, x_158], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf400, (196, 192), (192, 1), 0), reinterpret_tensor(arg288_1, (192, 768), (1, 192), 0), out=buf401)
            del arg288_1
            assert_size_stride(arg289_1, (768, ), (1, ), 'input')
            buf402 = reinterpret_tensor(buf401, (1, 196, 768), (150528, 768, 1), 0); del buf401  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf402, arg289_1, 150528, stream=raw_stream0)
            del arg289_1
            assert_size_stride(arg290_1, (192, 768), (768, 1), 'input')
            buf403 = reinterpret_tensor(buf400, (196, 192), (192, 1), 0); del buf400  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_159, x_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf402, (196, 768), (768, 1), 0), reinterpret_tensor(arg290_1, (768, 192), (1, 768), 0), out=buf403)
            del arg290_1
            del buf402
            assert_size_stride_grouped((arg285_1, arg291_1, arg293_1, arg294_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf407 = reinterpret_tensor(buf395, (1, 196, 192), (37632, 192, 1), 0); del buf395  # reuse
            # Topologically Sorted Source Nodes: [x_161, mul_47, x_163, layer_norm_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf396, arg285_1, arg291_1, buf403, arg293_1, arg294_1, buf407, 196, 192, stream=raw_stream0)
            del arg293_1
            del arg294_1
            assert_size_stride_grouped((arg296_1, arg295_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf408 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_161, mul_47, x_163, layer_norm_32, linear_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg296_1, reinterpret_tensor(buf407, (196, 192), (192, 1), 0), reinterpret_tensor(arg295_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf408)
            del arg295_1
            del arg296_1
            buf409 = reinterpret_tensor(buf407, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf407  # reuse
            # Topologically Sorted Source Nodes: [linear_96, reshape_32, qkv_16, getitem_48, q_16], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf408, buf409, 37632, stream=raw_stream0)
            buf410 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_96, reshape_32, qkv_16, getitem_48, q_16, attn_80, k_16, transpose_33], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf409, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf408, (4, 48, 196), (48, 1, 576), 192), out=buf410)
            del buf409
            assert_size_stride_grouped((arg297_1, arg298_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf411 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_80, permute_81, linear_97], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf410, arg297_1, arg298_1, buf411, 153664, stream=raw_stream0)
            del arg297_1
            del arg298_1
            del buf410
            buf412 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf413 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_81, attn_82], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf411, buf412, buf413, 1568, 98, stream=raw_stream0)
            buf414 = buf390; del buf390  # reuse
            buf415 = buf389; del buf389  # reuse
            # Topologically Sorted Source Nodes: [attn_81, attn_82], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf412, buf413, buf414, buf415, 196, 4, 2, stream=raw_stream0)
            del buf412
            del buf413
            buf416 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_81, attn_82], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf411, buf414, buf415, buf416, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg299_1, arg300_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf417 = buf411; del buf411  # reuse
            # Topologically Sorted Source Nodes: [attn_81, attn_82, permute_83, linear_98], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf416, arg299_1, arg300_1, buf417, 153664, stream=raw_stream0)
            del arg299_1
            del arg300_1
            del buf416
            buf418 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_96, reshape_32, qkv_16, attn_83, matmul_33, v_16], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf417, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf408, (4, 196, 48), (48, 576, 1), 384), out=buf418)
            del buf408
            del buf417
            buf419 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_33, transpose_34, x_164], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf418, buf419, 37632, stream=raw_stream0)
            assert_size_stride(arg301_1, (192, 192), (192, 1), 'input')
            buf420 = reinterpret_tensor(buf418, (196, 192), (192, 1), 0); del buf418  # reuse
            # Topologically Sorted Source Nodes: [matmul_33, transpose_34, x_164, x_165], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf419, (196, 192), (192, 1), 0), reinterpret_tensor(arg301_1, (192, 192), (1, 192), 0), out=buf420)
            del arg301_1
            assert_size_stride_grouped((arg292_1, arg302_1, arg304_1, arg305_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf421 = buf396; del buf396  # reuse
            buf425 = reinterpret_tensor(buf419, (1, 196, 192), (37632, 192, 1), 0); del buf419  # reuse
            # Topologically Sorted Source Nodes: [x_161, mul_47, x_163, x_165, mul_49, x_167, layer_norm_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf421, arg285_1, arg291_1, buf403, arg292_1, arg302_1, buf420, arg304_1, arg305_1, buf425, 196, 192, stream=raw_stream0)
            del arg285_1
            del arg291_1
            del arg292_1
            del arg302_1
            del arg304_1
            del arg305_1
            del buf403
            assert_size_stride(arg306_1, (768, 192), (192, 1), 'input')
            buf426 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_33, x_168], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf425, (196, 192), (192, 1), 0), reinterpret_tensor(arg306_1, (192, 768), (1, 192), 0), out=buf426)
            del arg306_1
            assert_size_stride(arg307_1, (768, ), (1, ), 'input')
            buf427 = reinterpret_tensor(buf426, (1, 196, 768), (150528, 768, 1), 0); del buf426  # reuse
            # Topologically Sorted Source Nodes: [x_168, x_169], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf427, arg307_1, 150528, stream=raw_stream0)
            del arg307_1
            assert_size_stride(arg308_1, (192, 768), (768, 1), 'input')
            buf428 = reinterpret_tensor(buf425, (196, 192), (192, 1), 0); del buf425  # reuse
            # Topologically Sorted Source Nodes: [x_168, x_169, x_171], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf427, (196, 768), (768, 1), 0), reinterpret_tensor(arg308_1, (768, 192), (1, 768), 0), out=buf428)
            del arg308_1
            del buf427
            assert_size_stride_grouped((arg303_1, arg309_1, arg311_1, arg312_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf432 = reinterpret_tensor(buf420, (1, 196, 192), (37632, 192, 1), 0); del buf420  # reuse
            # Topologically Sorted Source Nodes: [x_171, mul_50, x_173, layer_norm_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf421, arg303_1, arg309_1, buf428, arg311_1, arg312_1, buf432, 196, 192, stream=raw_stream0)
            del arg311_1
            del arg312_1
            assert_size_stride_grouped((arg314_1, arg313_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf433 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_171, mul_50, x_173, layer_norm_34, linear_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg314_1, reinterpret_tensor(buf432, (196, 192), (192, 1), 0), reinterpret_tensor(arg313_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf433)
            del arg313_1
            del arg314_1
            buf434 = reinterpret_tensor(buf432, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf432  # reuse
            # Topologically Sorted Source Nodes: [linear_102, reshape_34, qkv_17, getitem_51, q_17], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf433, buf434, 37632, stream=raw_stream0)
            buf435 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_102, reshape_34, qkv_17, getitem_51, q_17, attn_85, k_17, transpose_35], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf434, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf433, (4, 48, 196), (48, 1, 576), 192), out=buf435)
            del buf434
            assert_size_stride_grouped((arg315_1, arg316_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf436 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_85, permute_86, linear_103], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf435, arg315_1, arg316_1, buf436, 153664, stream=raw_stream0)
            del arg315_1
            del arg316_1
            del buf435
            buf437 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf438 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_86, attn_87], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf436, buf437, buf438, 1568, 98, stream=raw_stream0)
            buf439 = buf415; del buf415  # reuse
            buf440 = buf414; del buf414  # reuse
            # Topologically Sorted Source Nodes: [attn_86, attn_87], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf437, buf438, buf439, buf440, 196, 4, 2, stream=raw_stream0)
            del buf437
            del buf438
            buf441 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_86, attn_87], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf436, buf439, buf440, buf441, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg317_1, arg318_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf442 = buf436; del buf436  # reuse
            # Topologically Sorted Source Nodes: [attn_86, attn_87, permute_88, linear_104], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf441, arg317_1, arg318_1, buf442, 153664, stream=raw_stream0)
            del arg317_1
            del arg318_1
            del buf441
            buf443 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_102, reshape_34, qkv_17, attn_88, matmul_35, v_17], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf442, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf433, (4, 196, 48), (48, 576, 1), 384), out=buf443)
            del buf433
            del buf442
            buf444 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_35, transpose_36, x_174], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf443, buf444, 37632, stream=raw_stream0)
            assert_size_stride(arg319_1, (192, 192), (192, 1), 'input')
            buf445 = reinterpret_tensor(buf443, (196, 192), (192, 1), 0); del buf443  # reuse
            # Topologically Sorted Source Nodes: [matmul_35, transpose_36, x_174, x_175], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf444, (196, 192), (192, 1), 0), reinterpret_tensor(arg319_1, (192, 192), (1, 192), 0), out=buf445)
            del arg319_1
            assert_size_stride_grouped((arg310_1, arg320_1, arg322_1, arg323_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf446 = buf421; del buf421  # reuse
            buf450 = reinterpret_tensor(buf444, (1, 196, 192), (37632, 192, 1), 0); del buf444  # reuse
            # Topologically Sorted Source Nodes: [x_171, mul_50, x_173, x_175, mul_52, x_177, layer_norm_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf446, arg303_1, arg309_1, buf428, arg310_1, arg320_1, buf445, arg322_1, arg323_1, buf450, 196, 192, stream=raw_stream0)
            del arg303_1
            del arg309_1
            del arg310_1
            del arg320_1
            del arg322_1
            del arg323_1
            del buf428
            assert_size_stride(arg324_1, (768, 192), (192, 1), 'input')
            buf451 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_35, x_178], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf450, (196, 192), (192, 1), 0), reinterpret_tensor(arg324_1, (192, 768), (1, 192), 0), out=buf451)
            del arg324_1
            assert_size_stride(arg325_1, (768, ), (1, ), 'input')
            buf452 = reinterpret_tensor(buf451, (1, 196, 768), (150528, 768, 1), 0); del buf451  # reuse
            # Topologically Sorted Source Nodes: [x_178, x_179], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf452, arg325_1, 150528, stream=raw_stream0)
            del arg325_1
            assert_size_stride(arg326_1, (192, 768), (768, 1), 'input')
            buf453 = reinterpret_tensor(buf450, (196, 192), (192, 1), 0); del buf450  # reuse
            # Topologically Sorted Source Nodes: [x_178, x_179, x_181], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf452, (196, 768), (768, 1), 0), reinterpret_tensor(arg326_1, (768, 192), (1, 768), 0), out=buf453)
            del arg326_1
            del buf452
            assert_size_stride_grouped((arg321_1, arg327_1, arg329_1, arg330_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf457 = reinterpret_tensor(buf445, (1, 196, 192), (37632, 192, 1), 0); del buf445  # reuse
            # Topologically Sorted Source Nodes: [x_181, mul_53, x_183, layer_norm_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf446, arg321_1, arg327_1, buf453, arg329_1, arg330_1, buf457, 196, 192, stream=raw_stream0)
            del arg329_1
            del arg330_1
            assert_size_stride_grouped((arg332_1, arg331_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf458 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_181, mul_53, x_183, layer_norm_36, linear_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg332_1, reinterpret_tensor(buf457, (196, 192), (192, 1), 0), reinterpret_tensor(arg331_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf458)
            del arg331_1
            del arg332_1
            buf459 = reinterpret_tensor(buf457, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf457  # reuse
            # Topologically Sorted Source Nodes: [linear_108, reshape_36, qkv_18, getitem_54, q_18], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf458, buf459, 37632, stream=raw_stream0)
            buf460 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_108, reshape_36, qkv_18, getitem_54, q_18, attn_90, k_18, transpose_37], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf459, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf458, (4, 48, 196), (48, 1, 576), 192), out=buf460)
            del buf459
            assert_size_stride_grouped((arg333_1, arg334_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf461 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_90, permute_91, linear_109], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf460, arg333_1, arg334_1, buf461, 153664, stream=raw_stream0)
            del arg333_1
            del arg334_1
            del buf460
            buf462 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf463 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_91, attn_92], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf461, buf462, buf463, 1568, 98, stream=raw_stream0)
            buf464 = buf440; del buf440  # reuse
            buf465 = buf439; del buf439  # reuse
            # Topologically Sorted Source Nodes: [attn_91, attn_92], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf462, buf463, buf464, buf465, 196, 4, 2, stream=raw_stream0)
            del buf462
            del buf463
            buf466 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_91, attn_92], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf461, buf464, buf465, buf466, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg335_1, arg336_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf467 = buf461; del buf461  # reuse
            # Topologically Sorted Source Nodes: [attn_91, attn_92, permute_93, linear_110], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf466, arg335_1, arg336_1, buf467, 153664, stream=raw_stream0)
            del arg335_1
            del arg336_1
            del buf466
            buf468 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_108, reshape_36, qkv_18, attn_93, matmul_37, v_18], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf467, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf458, (4, 196, 48), (48, 576, 1), 384), out=buf468)
            del buf458
            del buf467
            buf469 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_37, transpose_38, x_184], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf468, buf469, 37632, stream=raw_stream0)
            assert_size_stride(arg337_1, (192, 192), (192, 1), 'input')
            buf470 = reinterpret_tensor(buf468, (196, 192), (192, 1), 0); del buf468  # reuse
            # Topologically Sorted Source Nodes: [matmul_37, transpose_38, x_184, x_185], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf469, (196, 192), (192, 1), 0), reinterpret_tensor(arg337_1, (192, 192), (1, 192), 0), out=buf470)
            del arg337_1
            assert_size_stride_grouped((arg328_1, arg338_1, arg340_1, arg341_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf471 = buf446; del buf446  # reuse
            buf475 = reinterpret_tensor(buf469, (1, 196, 192), (37632, 192, 1), 0); del buf469  # reuse
            # Topologically Sorted Source Nodes: [x_181, mul_53, x_183, x_185, mul_55, x_187, layer_norm_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf471, arg321_1, arg327_1, buf453, arg328_1, arg338_1, buf470, arg340_1, arg341_1, buf475, 196, 192, stream=raw_stream0)
            del arg321_1
            del arg327_1
            del arg328_1
            del arg338_1
            del arg340_1
            del arg341_1
            del buf453
            assert_size_stride(arg342_1, (768, 192), (192, 1), 'input')
            buf476 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_37, x_188], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf475, (196, 192), (192, 1), 0), reinterpret_tensor(arg342_1, (192, 768), (1, 192), 0), out=buf476)
            del arg342_1
            assert_size_stride(arg343_1, (768, ), (1, ), 'input')
            buf477 = reinterpret_tensor(buf476, (1, 196, 768), (150528, 768, 1), 0); del buf476  # reuse
            # Topologically Sorted Source Nodes: [x_188, x_189], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf477, arg343_1, 150528, stream=raw_stream0)
            del arg343_1
            assert_size_stride(arg344_1, (192, 768), (768, 1), 'input')
            buf478 = reinterpret_tensor(buf475, (196, 192), (192, 1), 0); del buf475  # reuse
            # Topologically Sorted Source Nodes: [x_188, x_189, x_191], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf477, (196, 768), (768, 1), 0), reinterpret_tensor(arg344_1, (768, 192), (1, 768), 0), out=buf478)
            del arg344_1
            del buf477
            assert_size_stride_grouped((arg339_1, arg345_1, arg347_1, arg348_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf482 = reinterpret_tensor(buf470, (1, 196, 192), (37632, 192, 1), 0); del buf470  # reuse
            # Topologically Sorted Source Nodes: [x_191, mul_56, x_193, layer_norm_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf471, arg339_1, arg345_1, buf478, arg347_1, arg348_1, buf482, 196, 192, stream=raw_stream0)
            del arg347_1
            del arg348_1
            assert_size_stride_grouped((arg350_1, arg349_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf483 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_191, mul_56, x_193, layer_norm_38, linear_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg350_1, reinterpret_tensor(buf482, (196, 192), (192, 1), 0), reinterpret_tensor(arg349_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf483)
            del arg349_1
            del arg350_1
            buf484 = reinterpret_tensor(buf482, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf482  # reuse
            # Topologically Sorted Source Nodes: [linear_114, reshape_38, qkv_19, getitem_57, q_19], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf483, buf484, 37632, stream=raw_stream0)
            buf485 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_114, reshape_38, qkv_19, getitem_57, q_19, attn_95, k_19, transpose_39], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf484, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf483, (4, 48, 196), (48, 1, 576), 192), out=buf485)
            del buf484
            assert_size_stride_grouped((arg351_1, arg352_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf486 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_95, permute_96, linear_115], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf485, arg351_1, arg352_1, buf486, 153664, stream=raw_stream0)
            del arg351_1
            del arg352_1
            del buf485
            buf487 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf488 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_96, attn_97], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf486, buf487, buf488, 1568, 98, stream=raw_stream0)
            buf489 = buf465; del buf465  # reuse
            buf490 = buf464; del buf464  # reuse
            # Topologically Sorted Source Nodes: [attn_96, attn_97], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf487, buf488, buf489, buf490, 196, 4, 2, stream=raw_stream0)
            del buf487
            del buf488
            buf491 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_96, attn_97], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf486, buf489, buf490, buf491, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg353_1, arg354_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf492 = buf486; del buf486  # reuse
            # Topologically Sorted Source Nodes: [attn_96, attn_97, permute_98, linear_116], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf491, arg353_1, arg354_1, buf492, 153664, stream=raw_stream0)
            del arg353_1
            del arg354_1
            del buf491
            buf493 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_114, reshape_38, qkv_19, attn_98, matmul_39, v_19], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf492, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf483, (4, 196, 48), (48, 576, 1), 384), out=buf493)
            del buf483
            del buf492
            buf494 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_39, transpose_40, x_194], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf493, buf494, 37632, stream=raw_stream0)
            assert_size_stride(arg355_1, (192, 192), (192, 1), 'input')
            buf495 = reinterpret_tensor(buf493, (196, 192), (192, 1), 0); del buf493  # reuse
            # Topologically Sorted Source Nodes: [matmul_39, transpose_40, x_194, x_195], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf494, (196, 192), (192, 1), 0), reinterpret_tensor(arg355_1, (192, 192), (1, 192), 0), out=buf495)
            del arg355_1
            assert_size_stride_grouped((arg346_1, arg356_1, arg358_1, arg359_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf496 = buf471; del buf471  # reuse
            buf500 = reinterpret_tensor(buf494, (1, 196, 192), (37632, 192, 1), 0); del buf494  # reuse
            # Topologically Sorted Source Nodes: [x_191, mul_56, x_193, x_195, mul_58, x_197, layer_norm_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf496, arg339_1, arg345_1, buf478, arg346_1, arg356_1, buf495, arg358_1, arg359_1, buf500, 196, 192, stream=raw_stream0)
            del arg339_1
            del arg345_1
            del arg346_1
            del arg356_1
            del arg358_1
            del arg359_1
            del buf478
            assert_size_stride(arg360_1, (768, 192), (192, 1), 'input')
            buf501 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_39, x_198], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf500, (196, 192), (192, 1), 0), reinterpret_tensor(arg360_1, (192, 768), (1, 192), 0), out=buf501)
            del arg360_1
            assert_size_stride(arg361_1, (768, ), (1, ), 'input')
            buf502 = reinterpret_tensor(buf501, (1, 196, 768), (150528, 768, 1), 0); del buf501  # reuse
            # Topologically Sorted Source Nodes: [x_198, x_199], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf502, arg361_1, 150528, stream=raw_stream0)
            del arg361_1
            assert_size_stride(arg362_1, (192, 768), (768, 1), 'input')
            buf503 = reinterpret_tensor(buf500, (196, 192), (192, 1), 0); del buf500  # reuse
            # Topologically Sorted Source Nodes: [x_198, x_199, x_201], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf502, (196, 768), (768, 1), 0), reinterpret_tensor(arg362_1, (768, 192), (1, 768), 0), out=buf503)
            del arg362_1
            del buf502
            assert_size_stride_grouped((arg357_1, arg363_1, arg365_1, arg366_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf507 = reinterpret_tensor(buf495, (1, 196, 192), (37632, 192, 1), 0); del buf495  # reuse
            # Topologically Sorted Source Nodes: [x_201, mul_59, x_203, layer_norm_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf496, arg357_1, arg363_1, buf503, arg365_1, arg366_1, buf507, 196, 192, stream=raw_stream0)
            del arg365_1
            del arg366_1
            assert_size_stride_grouped((arg368_1, arg367_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf508 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_201, mul_59, x_203, layer_norm_40, linear_120], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg368_1, reinterpret_tensor(buf507, (196, 192), (192, 1), 0), reinterpret_tensor(arg367_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf508)
            del arg367_1
            del arg368_1
            buf509 = reinterpret_tensor(buf507, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf507  # reuse
            # Topologically Sorted Source Nodes: [linear_120, reshape_40, qkv_20, getitem_60, q_20], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf508, buf509, 37632, stream=raw_stream0)
            buf510 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_120, reshape_40, qkv_20, getitem_60, q_20, attn_100, k_20, transpose_41], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf509, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf508, (4, 48, 196), (48, 1, 576), 192), out=buf510)
            del buf509
            assert_size_stride_grouped((arg369_1, arg370_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf511 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_100, permute_101, linear_121], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf510, arg369_1, arg370_1, buf511, 153664, stream=raw_stream0)
            del arg369_1
            del arg370_1
            del buf510
            buf512 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf513 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_101, attn_102], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf511, buf512, buf513, 1568, 98, stream=raw_stream0)
            buf514 = buf490; del buf490  # reuse
            buf515 = buf489; del buf489  # reuse
            # Topologically Sorted Source Nodes: [attn_101, attn_102], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf512, buf513, buf514, buf515, 196, 4, 2, stream=raw_stream0)
            del buf512
            del buf513
            buf516 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_101, attn_102], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf511, buf514, buf515, buf516, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg371_1, arg372_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf517 = buf511; del buf511  # reuse
            # Topologically Sorted Source Nodes: [attn_101, attn_102, permute_103, linear_122], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf516, arg371_1, arg372_1, buf517, 153664, stream=raw_stream0)
            del arg371_1
            del arg372_1
            del buf516
            buf518 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_120, reshape_40, qkv_20, attn_103, matmul_41, v_20], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf517, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf508, (4, 196, 48), (48, 576, 1), 384), out=buf518)
            del buf508
            del buf517
            buf519 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_41, transpose_42, x_204], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf518, buf519, 37632, stream=raw_stream0)
            assert_size_stride(arg373_1, (192, 192), (192, 1), 'input')
            buf520 = reinterpret_tensor(buf518, (196, 192), (192, 1), 0); del buf518  # reuse
            # Topologically Sorted Source Nodes: [matmul_41, transpose_42, x_204, x_205], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf519, (196, 192), (192, 1), 0), reinterpret_tensor(arg373_1, (192, 192), (1, 192), 0), out=buf520)
            del arg373_1
            assert_size_stride_grouped((arg364_1, arg374_1, arg376_1, arg377_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf521 = buf496; del buf496  # reuse
            buf525 = reinterpret_tensor(buf519, (1, 196, 192), (37632, 192, 1), 0); del buf519  # reuse
            # Topologically Sorted Source Nodes: [x_201, mul_59, x_203, x_205, mul_61, x_207, layer_norm_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf521, arg357_1, arg363_1, buf503, arg364_1, arg374_1, buf520, arg376_1, arg377_1, buf525, 196, 192, stream=raw_stream0)
            del arg357_1
            del arg363_1
            del arg364_1
            del arg374_1
            del arg376_1
            del arg377_1
            del buf503
            assert_size_stride(arg378_1, (768, 192), (192, 1), 'input')
            buf526 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_41, x_208], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf525, (196, 192), (192, 1), 0), reinterpret_tensor(arg378_1, (192, 768), (1, 192), 0), out=buf526)
            del arg378_1
            assert_size_stride(arg379_1, (768, ), (1, ), 'input')
            buf527 = reinterpret_tensor(buf526, (1, 196, 768), (150528, 768, 1), 0); del buf526  # reuse
            # Topologically Sorted Source Nodes: [x_208, x_209], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf527, arg379_1, 150528, stream=raw_stream0)
            del arg379_1
            assert_size_stride(arg380_1, (192, 768), (768, 1), 'input')
            buf528 = reinterpret_tensor(buf525, (196, 192), (192, 1), 0); del buf525  # reuse
            # Topologically Sorted Source Nodes: [x_208, x_209, x_211], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf527, (196, 768), (768, 1), 0), reinterpret_tensor(arg380_1, (768, 192), (1, 768), 0), out=buf528)
            del arg380_1
            del buf527
            assert_size_stride_grouped((arg375_1, arg381_1, arg383_1, arg384_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf532 = reinterpret_tensor(buf520, (1, 196, 192), (37632, 192, 1), 0); del buf520  # reuse
            # Topologically Sorted Source Nodes: [x_211, mul_62, x_213, layer_norm_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf521, arg375_1, arg381_1, buf528, arg383_1, arg384_1, buf532, 196, 192, stream=raw_stream0)
            del arg383_1
            del arg384_1
            assert_size_stride_grouped((arg386_1, arg385_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf533 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_211, mul_62, x_213, layer_norm_42, linear_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg386_1, reinterpret_tensor(buf532, (196, 192), (192, 1), 0), reinterpret_tensor(arg385_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf533)
            del arg385_1
            del arg386_1
            buf534 = reinterpret_tensor(buf532, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf532  # reuse
            # Topologically Sorted Source Nodes: [linear_126, reshape_42, qkv_21, getitem_63, q_21], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf533, buf534, 37632, stream=raw_stream0)
            buf535 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_126, reshape_42, qkv_21, getitem_63, q_21, attn_105, k_21, transpose_43], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf534, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf533, (4, 48, 196), (48, 1, 576), 192), out=buf535)
            del buf534
            assert_size_stride_grouped((arg387_1, arg388_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf536 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_105, permute_106, linear_127], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf535, arg387_1, arg388_1, buf536, 153664, stream=raw_stream0)
            del arg387_1
            del arg388_1
            del buf535
            buf537 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf538 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_106, attn_107], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf536, buf537, buf538, 1568, 98, stream=raw_stream0)
            buf539 = buf515; del buf515  # reuse
            buf540 = buf514; del buf514  # reuse
            # Topologically Sorted Source Nodes: [attn_106, attn_107], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf537, buf538, buf539, buf540, 196, 4, 2, stream=raw_stream0)
            del buf537
            del buf538
            buf541 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_106, attn_107], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf536, buf539, buf540, buf541, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg389_1, arg390_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf542 = buf536; del buf536  # reuse
            # Topologically Sorted Source Nodes: [attn_106, attn_107, permute_108, linear_128], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf541, arg389_1, arg390_1, buf542, 153664, stream=raw_stream0)
            del arg389_1
            del arg390_1
            del buf541
            buf543 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_126, reshape_42, qkv_21, attn_108, matmul_43, v_21], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf542, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf533, (4, 196, 48), (48, 576, 1), 384), out=buf543)
            del buf533
            del buf542
            buf544 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_43, transpose_44, x_214], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf543, buf544, 37632, stream=raw_stream0)
            assert_size_stride(arg391_1, (192, 192), (192, 1), 'input')
            buf545 = reinterpret_tensor(buf543, (196, 192), (192, 1), 0); del buf543  # reuse
            # Topologically Sorted Source Nodes: [matmul_43, transpose_44, x_214, x_215], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf544, (196, 192), (192, 1), 0), reinterpret_tensor(arg391_1, (192, 192), (1, 192), 0), out=buf545)
            del arg391_1
            assert_size_stride_grouped((arg382_1, arg392_1, arg394_1, arg395_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf546 = buf521; del buf521  # reuse
            buf550 = reinterpret_tensor(buf544, (1, 196, 192), (37632, 192, 1), 0); del buf544  # reuse
            # Topologically Sorted Source Nodes: [x_211, mul_62, x_213, x_215, mul_64, x_217, layer_norm_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf546, arg375_1, arg381_1, buf528, arg382_1, arg392_1, buf545, arg394_1, arg395_1, buf550, 196, 192, stream=raw_stream0)
            del arg375_1
            del arg381_1
            del arg382_1
            del arg392_1
            del arg394_1
            del arg395_1
            del buf528
            assert_size_stride(arg396_1, (768, 192), (192, 1), 'input')
            buf551 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_43, x_218], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf550, (196, 192), (192, 1), 0), reinterpret_tensor(arg396_1, (192, 768), (1, 192), 0), out=buf551)
            del arg396_1
            assert_size_stride(arg397_1, (768, ), (1, ), 'input')
            buf552 = reinterpret_tensor(buf551, (1, 196, 768), (150528, 768, 1), 0); del buf551  # reuse
            # Topologically Sorted Source Nodes: [x_218, x_219], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf552, arg397_1, 150528, stream=raw_stream0)
            del arg397_1
            assert_size_stride(arg398_1, (192, 768), (768, 1), 'input')
            buf553 = reinterpret_tensor(buf550, (196, 192), (192, 1), 0); del buf550  # reuse
            # Topologically Sorted Source Nodes: [x_218, x_219, x_221], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf552, (196, 768), (768, 1), 0), reinterpret_tensor(arg398_1, (768, 192), (1, 768), 0), out=buf553)
            del arg398_1
            del buf552
            assert_size_stride_grouped((arg393_1, arg399_1, arg401_1, arg402_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf557 = reinterpret_tensor(buf545, (1, 196, 192), (37632, 192, 1), 0); del buf545  # reuse
            # Topologically Sorted Source Nodes: [x_221, mul_65, x_223, layer_norm_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf546, arg393_1, arg399_1, buf553, arg401_1, arg402_1, buf557, 196, 192, stream=raw_stream0)
            del arg401_1
            del arg402_1
            assert_size_stride_grouped((arg404_1, arg403_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf558 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_221, mul_65, x_223, layer_norm_44, linear_132], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg404_1, reinterpret_tensor(buf557, (196, 192), (192, 1), 0), reinterpret_tensor(arg403_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf558)
            del arg403_1
            del arg404_1
            buf559 = reinterpret_tensor(buf557, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf557  # reuse
            # Topologically Sorted Source Nodes: [linear_132, reshape_44, qkv_22, getitem_66, q_22], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf558, buf559, 37632, stream=raw_stream0)
            buf560 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_132, reshape_44, qkv_22, getitem_66, q_22, attn_110, k_22, transpose_45], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf559, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf558, (4, 48, 196), (48, 1, 576), 192), out=buf560)
            del buf559
            assert_size_stride_grouped((arg405_1, arg406_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf561 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_110, permute_111, linear_133], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf560, arg405_1, arg406_1, buf561, 153664, stream=raw_stream0)
            del arg405_1
            del arg406_1
            del buf560
            buf562 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf563 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_111, attn_112], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf561, buf562, buf563, 1568, 98, stream=raw_stream0)
            buf564 = buf540; del buf540  # reuse
            buf565 = buf539; del buf539  # reuse
            # Topologically Sorted Source Nodes: [attn_111, attn_112], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf562, buf563, buf564, buf565, 196, 4, 2, stream=raw_stream0)
            del buf562
            del buf563
            buf566 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_111, attn_112], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf561, buf564, buf565, buf566, 4, 38416, stream=raw_stream0)
            assert_size_stride_grouped((arg407_1, arg408_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf567 = buf561; del buf561  # reuse
            # Topologically Sorted Source Nodes: [attn_111, attn_112, permute_113, linear_134], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf566, arg407_1, arg408_1, buf567, 153664, stream=raw_stream0)
            del arg407_1
            del arg408_1
            del buf566
            buf568 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_132, reshape_44, qkv_22, attn_113, matmul_45, v_22], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf567, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf558, (4, 196, 48), (48, 576, 1), 384), out=buf568)
            del buf558
            del buf567
            buf569 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_45, transpose_46, x_224], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf568, buf569, 37632, stream=raw_stream0)
            assert_size_stride(arg409_1, (192, 192), (192, 1), 'input')
            buf570 = reinterpret_tensor(buf568, (196, 192), (192, 1), 0); del buf568  # reuse
            # Topologically Sorted Source Nodes: [matmul_45, transpose_46, x_224, x_225], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf569, (196, 192), (192, 1), 0), reinterpret_tensor(arg409_1, (192, 192), (1, 192), 0), out=buf570)
            del arg409_1
            assert_size_stride_grouped((arg400_1, arg410_1, arg412_1, arg413_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf571 = buf546; del buf546  # reuse
            buf575 = reinterpret_tensor(buf569, (1, 196, 192), (37632, 192, 1), 0); del buf569  # reuse
            # Topologically Sorted Source Nodes: [x_221, mul_65, x_223, x_225, mul_67, x_227, layer_norm_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf571, arg393_1, arg399_1, buf553, arg400_1, arg410_1, buf570, arg412_1, arg413_1, buf575, 196, 192, stream=raw_stream0)
            del arg393_1
            del arg399_1
            del arg400_1
            del arg410_1
            del arg412_1
            del arg413_1
            del buf553
            assert_size_stride(arg414_1, (768, 192), (192, 1), 'input')
            buf576 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_45, x_228], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf575, (196, 192), (192, 1), 0), reinterpret_tensor(arg414_1, (192, 768), (1, 192), 0), out=buf576)
            del arg414_1
            assert_size_stride(arg415_1, (768, ), (1, ), 'input')
            buf577 = reinterpret_tensor(buf576, (1, 196, 768), (150528, 768, 1), 0); del buf576  # reuse
            # Topologically Sorted Source Nodes: [x_228, x_229], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf577, arg415_1, 150528, stream=raw_stream0)
            del arg415_1
            assert_size_stride(arg416_1, (192, 768), (768, 1), 'input')
            buf578 = reinterpret_tensor(buf575, (196, 192), (192, 1), 0); del buf575  # reuse
            # Topologically Sorted Source Nodes: [x_228, x_229, x_231], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf577, (196, 768), (768, 1), 0), reinterpret_tensor(arg416_1, (768, 192), (1, 768), 0), out=buf578)
            del arg416_1
            del buf577
            assert_size_stride_grouped((arg411_1, arg417_1, arg419_1, arg420_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf582 = reinterpret_tensor(buf570, (1, 196, 192), (37632, 192, 1), 0); del buf570  # reuse
            # Topologically Sorted Source Nodes: [x_231, mul_68, x_233, layer_norm_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_12.run(buf571, arg411_1, arg417_1, buf578, arg419_1, arg420_1, buf582, 196, 192, stream=raw_stream0)
            del arg419_1
            del arg420_1
            assert_size_stride_grouped((arg422_1, arg421_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf583 = empty_strided_cuda((196, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_231, mul_68, x_233, layer_norm_46, linear_138], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg422_1, reinterpret_tensor(buf582, (196, 192), (192, 1), 0), reinterpret_tensor(arg421_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf583)
            del arg421_1
            del arg422_1
            buf584 = reinterpret_tensor(buf582, (1, 4, 196, 48), (37632, 9408, 48, 1), 0); del buf582  # reuse
            # Topologically Sorted Source Nodes: [linear_138, reshape_46, qkv_23, getitem_69, q_23], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_3.run(buf583, buf584, 37632, stream=raw_stream0)
            buf585 = empty_strided_cuda((4, 196, 196), (38416, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_138, reshape_46, qkv_23, getitem_69, q_23, attn_115, k_23, transpose_47], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf584, (4, 196, 48), (9408, 48, 1), 0), reinterpret_tensor(buf583, (4, 48, 196), (48, 1, 576), 192), out=buf585)
            del buf584
            assert_size_stride_grouped((arg423_1, arg424_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf586 = empty_strided_cuda((1, 196, 196, 4), (153664, 784, 4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_115, permute_116, linear_139], Original ATen: [aten.view, aten.permute, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_mm_permute_t_view_4.run(buf585, arg423_1, arg424_1, buf586, 153664, stream=raw_stream0)
            del arg423_1
            del arg424_1
            del buf585
            buf587 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            buf588 = empty_strided_cuda((1, 4, 196, 1, 2), (1568, 1, 8, 1568, 4), torch.float32)
            # Topologically Sorted Source Nodes: [attn_116, attn_117], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax_permute_prepare_softmax_online_5.run(buf586, buf587, buf588, 1568, 98, stream=raw_stream0)
            buf589 = buf565; del buf565  # reuse
            buf590 = buf564; del buf564  # reuse
            # Topologically Sorted Source Nodes: [attn_116, attn_117], Original ATen: [aten.permute, aten._softmax, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_permute_prepare_softmax_online_6.run(buf587, buf588, buf589, buf590, 196, 4, 2, stream=raw_stream0)
            del buf587
            del buf588
            buf591 = empty_strided_cuda((1, 4, 196, 196), (153728, 38432, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_116, attn_117], Original ATen: [aten.permute, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_permute_7.run(buf586, buf589, buf590, buf591, 4, 38416, stream=raw_stream0)
            del buf589
            del buf590
            assert_size_stride_grouped((arg425_1, arg426_1), ((4, 4), (4, )), ((4, 1), (1, )), 'input')
            buf592 = buf586; del buf586  # reuse
            # Topologically Sorted Source Nodes: [attn_116, attn_117, permute_118, linear_140], Original ATen: [aten.permute, aten._softmax, aten.view, aten.t, aten.mm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax__unsafe_view_add_mm_permute_t_view_8.run(buf591, arg425_1, arg426_1, buf592, 153664, stream=raw_stream0)
            del arg425_1
            del arg426_1
            del buf591
            buf593 = empty_strided_cuda((4, 196, 48), (9408, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_138, reshape_46, qkv_23, attn_118, matmul_47, v_23], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf592, (4, 196, 196), (1, 784, 4), 0), reinterpret_tensor(buf583, (4, 196, 48), (48, 576, 1), 384), out=buf593)
            del buf583
            del buf592
            buf594 = empty_strided_cuda((1, 196, 4, 48), (37632, 192, 48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_47, transpose_48, x_234], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_9.run(buf593, buf594, 37632, stream=raw_stream0)
            assert_size_stride(arg427_1, (192, 192), (192, 1), 'input')
            buf595 = reinterpret_tensor(buf593, (196, 192), (192, 1), 0); del buf593  # reuse
            # Topologically Sorted Source Nodes: [matmul_47, transpose_48, x_234, x_235], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf594, (196, 192), (192, 1), 0), reinterpret_tensor(arg427_1, (192, 192), (1, 192), 0), out=buf595)
            del arg427_1
            assert_size_stride_grouped((arg418_1, arg428_1, arg430_1, arg431_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf596 = buf571; del buf571  # reuse
            buf600 = reinterpret_tensor(buf594, (1, 196, 192), (37632, 192, 1), 0); del buf594  # reuse
            # Topologically Sorted Source Nodes: [x_231, mul_68, x_233, x_235, mul_70, x_237, layer_norm_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_13.run(buf596, arg411_1, arg417_1, buf578, arg418_1, arg428_1, buf595, arg430_1, arg431_1, buf600, 196, 192, stream=raw_stream0)
            del arg411_1
            del arg417_1
            del arg418_1
            del arg428_1
            del arg430_1
            del arg431_1
            del buf578
            del buf595
            assert_size_stride(arg432_1, (768, 192), (192, 1), 'input')
            buf601 = empty_strided_cuda((196, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_47, x_238], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf600, (196, 192), (192, 1), 0), reinterpret_tensor(arg432_1, (192, 768), (1, 192), 0), out=buf601)
            del arg432_1
            assert_size_stride(arg433_1, (768, ), (1, ), 'input')
            buf602 = reinterpret_tensor(buf601, (1, 196, 768), (150528, 768, 1), 0); del buf601  # reuse
            # Topologically Sorted Source Nodes: [x_238, x_239], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_11.run(buf602, arg433_1, 150528, stream=raw_stream0)
            del arg433_1
            assert_size_stride(arg434_1, (192, 768), (768, 1), 'input')
            buf603 = reinterpret_tensor(buf600, (196, 192), (192, 1), 0); del buf600  # reuse
            # Topologically Sorted Source Nodes: [x_238, x_239, x_241], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf602, (196, 768), (768, 1), 0), reinterpret_tensor(arg434_1, (768, 192), (1, 768), 0), out=buf603)
            del arg434_1
            del buf602
            assert_size_stride(arg436_1, (1, 1, 192), (192, 192, 1), 'input')
            buf606 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            buf604 = reinterpret_tensor(buf606, (1, 1, 192), (37824, 192, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cls_tokens, x_241, mul_71, x_243, u], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_cat_expand_mul_14.run(arg436_1, buf604, 192, stream=raw_stream0)
            assert_size_stride_grouped((arg429_1, arg435_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf605 = reinterpret_tensor(buf606, (1, 196, 192), (37824, 192, 1), 192)  # alias
            buf629 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            buf628 = reinterpret_tensor(buf629, (1, 196, 192), (37824, 192, 1), 192)  # alias
            # Topologically Sorted Source Nodes: [x_241, mul_71, x_243, u_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_cat_mul_15.run(buf596, arg429_1, arg435_1, buf603, buf605, buf628, 37632, stream=raw_stream0)
            del arg429_1
            del arg435_1
            del buf596
            del buf603
            assert_size_stride_grouped((arg438_1, arg439_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf610 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_48], Original ATen: [aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_16.run(buf606, arg438_1, arg439_1, buf610, 197, 192, stream=raw_stream0)
            del arg438_1
            del arg439_1
            del buf604
            assert_size_stride_grouped((arg441_1, arg440_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf611 = empty_strided_cuda((1, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_72, linear_144], Original ATen: [aten.select, aten.t, aten.addmm]
            extern_kernels.addmm(arg441_1, reinterpret_tensor(buf610, (1, 192), (192, 1), 0), reinterpret_tensor(arg440_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf611)
            del arg440_1
            del arg441_1
            assert_size_stride_grouped((arg443_1, arg442_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf612 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_145], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg443_1, reinterpret_tensor(buf610, (197, 192), (192, 1), 0), reinterpret_tensor(arg442_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf612)
            del arg442_1
            del arg443_1
            assert_size_stride_grouped((arg445_1, arg444_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf613 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_146], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg445_1, reinterpret_tensor(buf610, (197, 192), (192, 1), 0), reinterpret_tensor(arg444_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf613)
            del arg444_1
            del arg445_1
            # Topologically Sorted Source Nodes: [unsqueeze, reshape_48, q_24, linear_145, reshape_49, k_24, linear_146, reshape_50, v_24, x_cls], Original ATen: [aten.unsqueeze, aten.view, aten.permute, aten._unsafe_view, aten._scaled_dot_product_efficient_attention]
            buf614 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf611, (1, 4, 1, 48), (192, 48, 192, 1), 0), reinterpret_tensor(buf612, (1, 4, 197, 48), (37824, 48, 192, 1), 0), reinterpret_tensor(buf613, (1, 4, 197, 48), (37824, 48, 192, 1), 0), None, False)
            buf615 = buf614[0]
            assert_tensor_metadata(buf615, (1, 4, 1, 48), (192, 48, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf615, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf614
            assert_size_stride(arg446_1, (192, 192), (192, 1), 'input')
            buf619 = buf611; del buf611  # reuse
            # Topologically Sorted Source Nodes: [transpose_49, x_cls_1, x_cls_2], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf615, (1, 192), (192, 1), 0), reinterpret_tensor(arg446_1, (192, 192), (1, 192), 0), out=buf619)
            del arg446_1
            assert_size_stride_grouped((arg437_1, arg447_1, arg449_1, arg450_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf623 = reinterpret_tensor(buf615, (1, 1, 192), (192, 192, 1), 0); del buf615  # reuse
            # Topologically Sorted Source Nodes: [cls_tokens, x_cls_2, mul_72, x_cls_4, layer_norm_49], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17.run(arg436_1, arg437_1, arg447_1, buf619, arg449_1, arg450_1, buf623, 1, 192, stream=raw_stream0)
            del arg449_1
            del arg450_1
            assert_size_stride(arg451_1, (768, 192), (192, 1), 'input')
            buf624 = empty_strided_cuda((1, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cls_tokens, x_cls_2, mul_72, x_cls_4, layer_norm_49, x_244], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf623, (1, 192), (0, 1), 0), reinterpret_tensor(arg451_1, (192, 768), (1, 192), 0), out=buf624)
            del arg451_1
            assert_size_stride(arg452_1, (768, ), (1, ), 'input')
            buf625 = reinterpret_tensor(buf624, (1, 1, 768), (768, 768, 1), 0); del buf624  # reuse
            # Topologically Sorted Source Nodes: [x_244, x_245], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf625, arg452_1, 768, stream=raw_stream0)
            del arg452_1
            assert_size_stride(arg453_1, (192, 768), (768, 1), 'input')
            buf626 = reinterpret_tensor(buf623, (1, 192), (192, 1), 0); del buf623  # reuse
            # Topologically Sorted Source Nodes: [x_244, x_245, x_247], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf625, (1, 768), (0, 1), 0), reinterpret_tensor(arg453_1, (768, 192), (1, 768), 0), out=buf626)
            del arg453_1
            assert_size_stride_grouped((arg448_1, arg454_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf627 = reinterpret_tensor(buf629, (1, 1, 192), (37824, 192, 1), 0)  # alias
            # Topologically Sorted Source Nodes: [cls_tokens, x_cls_2, mul_72, x_cls_4, x_247, mul_73, x_cls_5], Original ATen: [aten.expand, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_expand_mul_19.run(arg436_1, arg437_1, arg447_1, buf619, arg448_1, arg454_1, buf626, buf627, 192, stream=raw_stream0)
            del arg436_1
            del arg437_1
            del arg447_1
            del arg448_1
            del arg454_1
            del buf619
            assert_size_stride_grouped((arg456_1, arg457_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf633 = reinterpret_tensor(buf613, (1, 197, 192), (37824, 192, 1), 0); del buf613  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_50], Original ATen: [aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_16.run(buf629, arg456_1, arg457_1, buf633, 197, 192, stream=raw_stream0)
            del arg456_1
            del arg457_1
            del buf628
            assert_size_stride_grouped((arg459_1, arg458_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf634 = buf626; del buf626  # reuse
            # Topologically Sorted Source Nodes: [getitem_73, linear_150], Original ATen: [aten.select, aten.t, aten.addmm]
            extern_kernels.addmm(arg459_1, reinterpret_tensor(buf633, (1, 192), (192, 1), 0), reinterpret_tensor(arg458_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf634)
            del arg458_1
            del arg459_1
            assert_size_stride_grouped((arg461_1, arg460_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf635 = buf612; del buf612  # reuse
            # Topologically Sorted Source Nodes: [linear_151], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg461_1, reinterpret_tensor(buf633, (197, 192), (192, 1), 0), reinterpret_tensor(arg460_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf635)
            del arg460_1
            del arg461_1
            assert_size_stride_grouped((arg463_1, arg462_1), ((192, ), (192, 192)), ((1, ), (192, 1)), 'input')
            buf636 = reinterpret_tensor(buf610, (197, 192), (192, 1), 0); del buf610  # reuse
            # Topologically Sorted Source Nodes: [linear_152], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg463_1, reinterpret_tensor(buf633, (197, 192), (192, 1), 0), reinterpret_tensor(arg462_1, (192, 192), (1, 192), 0), alpha=1, beta=1, out=buf636)
            del arg462_1
            del arg463_1
            del buf633
            # Topologically Sorted Source Nodes: [unsqueeze_1, reshape_52, q_25, linear_151, reshape_53, k_25, linear_152, reshape_54, v_25, x_cls_6], Original ATen: [aten.unsqueeze, aten.view, aten.permute, aten._unsafe_view, aten._scaled_dot_product_efficient_attention]
            buf637 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf634, (1, 4, 1, 48), (192, 48, 192, 1), 0), reinterpret_tensor(buf635, (1, 4, 197, 48), (37824, 48, 192, 1), 0), reinterpret_tensor(buf636, (1, 4, 197, 48), (37824, 48, 192, 1), 0), None, False)
            del buf635
            buf638 = buf637[0]
            assert_tensor_metadata(buf638, (1, 4, 1, 48), (192, 48, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf638, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf637
            assert_size_stride(arg464_1, (192, 192), (192, 1), 'input')
            buf642 = buf634; del buf634  # reuse
            # Topologically Sorted Source Nodes: [transpose_50, x_cls_7, x_cls_8], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf638, (1, 192), (192, 1), 0), reinterpret_tensor(arg464_1, (192, 192), (1, 192), 0), out=buf642)
            del arg464_1
            assert_size_stride_grouped((arg455_1, arg465_1, arg467_1, arg468_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf646 = reinterpret_tensor(buf638, (1, 1, 192), (192, 192, 1), 0); del buf638  # reuse
            # Topologically Sorted Source Nodes: [x_cls_8, mul_74, x_cls_10, layer_norm_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_expand_mul_native_layer_norm_17.run(buf627, arg455_1, arg465_1, buf642, arg467_1, arg468_1, buf646, 1, 192, stream=raw_stream0)
            del arg467_1
            del arg468_1
            assert_size_stride(arg469_1, (768, 192), (192, 1), 'input')
            buf647 = reinterpret_tensor(buf625, (1, 768), (768, 1), 0); del buf625  # reuse
            # Topologically Sorted Source Nodes: [x_cls_8, mul_74, x_cls_10, layer_norm_51, x_249], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf646, (1, 192), (0, 1), 0), reinterpret_tensor(arg469_1, (192, 768), (1, 192), 0), out=buf647)
            del arg469_1
            assert_size_stride(arg470_1, (768, ), (1, ), 'input')
            buf648 = reinterpret_tensor(buf647, (1, 1, 768), (768, 768, 1), 0); del buf647  # reuse
            # Topologically Sorted Source Nodes: [x_249, x_250], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf648, arg470_1, 768, stream=raw_stream0)
            del arg470_1
            assert_size_stride(arg471_1, (192, 768), (768, 1), 'input')
            buf649 = reinterpret_tensor(buf646, (1, 192), (192, 1), 0); del buf646  # reuse
            # Topologically Sorted Source Nodes: [x_249, x_250, x_252], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf648, (1, 768), (0, 1), 0), reinterpret_tensor(arg471_1, (768, 192), (1, 768), 0), out=buf649)
            del arg471_1
            del buf648
            assert_size_stride_grouped((arg466_1, arg472_1, arg473_1, arg474_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf650 = reinterpret_tensor(buf636, (1, 197, 192), (37824, 192, 1), 0); del buf636  # reuse
            buf654 = buf650; del buf650  # reuse
            # Topologically Sorted Source Nodes: [x_cls_8, mul_74, x_cls_10, x_252, mul_75, x_cls_11, x_254, x_255], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.add, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_mul_native_layer_norm_20.run(buf654, buf627, arg455_1, arg465_1, buf642, arg466_1, arg472_1, buf649, buf605, arg473_1, arg474_1, 197, 192, stream=raw_stream0)
            del arg455_1
            del arg465_1
            del arg466_1
            del arg472_1
            del arg473_1
            del arg474_1
            del buf605
            del buf606
            del buf627
            del buf629
            del buf642
            del buf649
            assert_size_stride_grouped((arg476_1, arg475_1), ((1000, ), (1000, 192)), ((1, ), (192, 1)), 'input')
            buf655 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_255, x_256, x_258], Original ATen: [aten.native_layer_norm, aten.select, aten.t, aten.addmm]
            extern_kernels.addmm(arg476_1, reinterpret_tensor(buf654, (1, 192), (0, 1), 0), reinterpret_tensor(arg475_1, (192, 1000), (1, 192), 0), alpha=1, beta=1, out=buf655)
            del arg475_1
            del arg476_1
            del buf654
        return (buf655, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((192, 3, 16, 16), (768, 256, 16, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((1, 196, 192), (37632, 192, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((4, 4), (4, 1), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((1, 1, 192), (192, 192, 1), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((1000, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

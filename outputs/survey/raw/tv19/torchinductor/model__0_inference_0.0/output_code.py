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


# kernel path: /workspace/work/survey/cache/4c/c4cc7zzrs3io52xzth2y4aqiwkdbozfka6fpcmfsjfso4hihy3re.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[96, 3, 7, 7][147, 49, 7, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 96, 109, 109][1140576, 11881, 109, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf0
triton_poi_fused_convolution_0 = async_compile.triton('triton_poi_fused_convolution_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 112896, 'x': 56448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 288
    xnumel = 49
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
    tmp0 = tl.load(in_ptr0 + (x2 + 49*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 147*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oj/cojyxbshjiotklkamcxgcrtgeikx3cfiwy63a7pnumiat7vepuo6.py
# Topologically Sorted Source Nodes: [input_1, input_2], Original ATen: [aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   input_1 => convolution
#   input_2 => relu
# Graph fragment:
#   %buf1 : Tensor "f32[1, 96, 109, 109][1140576, 1, 10464, 96]cuda:0" = PlaceHolder[target=buf1]
#   %arg1_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 96, 109, 109][1140576, 11881, 109, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu : Tensor "f32[1, 96, 109, 109][1140576, 11881, 109, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution,), kwargs = {})
#   return %relu
triton_poi_fused_convolution_relu_1 = async_compile.triton('triton_poi_fused_convolution_relu_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_relu_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 13687296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_relu_1(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1140576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bd/cbdfzsifk4pp5kcmo6fit4ddtve65l7ziwm554bju3n57fy5gtkf.py
# Topologically Sorted Source Nodes: [input_1, input_2, input_3], Original ATen: [aten.convolution, aten.relu, aten.max_pool2d_with_indices]
# Source node to ATen node mapping:
#   input_1 => convolution
#   input_2 => relu
#   input_3 => _low_memory_max_pool_with_offsets, getitem
# Graph fragment:
#   %relu : Tensor "f32[1, 96, 109, 109][1140576, 1, 10464, 96]cuda:0" = PlaceHolder[target=relu]
#   %convolution : Tensor "f32[1, 96, 109, 109][1140576, 11881, 109, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu : Tensor "f32[1, 96, 109, 109][1140576, 11881, 109, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution,), kwargs = {})
#   %_low_memory_max_pool_with_offsets : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool_with_offsets.default](args = (%relu, [3, 3], [2, 2], [0, 0], [1, 1], True), kwargs = {})
#   %getitem : Tensor "f32[1, 96, 54, 54][279936, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=operator.getitem](args = (%_low_memory_max_pool_with_offsets, 0), kwargs = {})
#   return %getitem
triton_poi_fused_convolution_max_pool2d_with_indices_relu_2 = async_compile.triton('triton_poi_fused_convolution_max_pool2d_with_indices_relu_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_max_pool2d_with_indices_relu_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 12317184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_max_pool2d_with_indices_relu_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 279936
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 96)
    x1 = ((xindex // 96) % 54)
    x2 = xindex // 5184
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 192*x1 + 20928*x2), xmask)
    tmp1 = tl.load(in_ptr0 + (96 + x0 + 192*x1 + 20928*x2), xmask)
    tmp3 = tl.load(in_ptr0 + (192 + x0 + 192*x1 + 20928*x2), xmask)
    tmp5 = tl.load(in_ptr0 + (10464 + x0 + 192*x1 + 20928*x2), xmask)
    tmp7 = tl.load(in_ptr0 + (10560 + x0 + 192*x1 + 20928*x2), xmask)
    tmp9 = tl.load(in_ptr0 + (10656 + x0 + 192*x1 + 20928*x2), xmask)
    tmp11 = tl.load(in_ptr0 + (20928 + x0 + 192*x1 + 20928*x2), xmask)
    tmp13 = tl.load(in_ptr0 + (21024 + x0 + 192*x1 + 20928*x2), xmask)
    tmp15 = tl.load(in_ptr0 + (21120 + x0 + 192*x1 + 20928*x2), xmask)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp10 = tl.maximum(tmp8, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp14 = tl.maximum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x3), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nu/cnuzq5kahrppbf3a6bvy6ruytfnat67s4k22lj7ssgorfiubisja.py
# Topologically Sorted Source Nodes: [conv2d_1, x], Original ATen: [aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   conv2d_1 => convolution_1
#   x => relu_1
# Graph fragment:
#   %buf4 : Tensor "f32[1, 16, 54, 54][46656, 1, 864, 16]cuda:0" = PlaceHolder[target=buf4]
#   %arg4_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %convolution_1 : Tensor "f32[1, 16, 54, 54][46656, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem, %arg3_1, %arg4_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_1 : Tensor "f32[1, 16, 54, 54][46656, 2916, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_1,), kwargs = {})
#   return %relu_1
triton_poi_fused_convolution_relu_3 = async_compile.triton('triton_poi_fused_convolution_relu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_relu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 559936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_relu_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46656
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ja/cjaibjnvetnkv7ildzxrfr6qx4enci6wjjd3dj32sskljl2z6zas.py
# Topologically Sorted Source Nodes: [conv2d_3], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   conv2d_3 => convolution_3
# Graph fragment:
#   %arg7_1 : Tensor "f32[64, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %convolution_3 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg7_1, %arg8_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf7
triton_poi_fused_convolution_4 = async_compile.triton('triton_poi_fused_convolution_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 73728, 'x': 36864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_4(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 16)
    y1 = yindex // 16
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 16*x2 + 144*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ys/cysuaew7lymfhdbgy7gult5rcw4w2zo3rmkfizru4k534nyl5wqy.py
# Topologically Sorted Source Nodes: [conv2d_2, relu_2, conv2d_3, relu_3, input_4], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_2 => convolution_2
#   conv2d_3 => convolution_3
#   input_4 => cat
#   relu_2 => relu_2
#   relu_3 => relu_3
# Graph fragment:
#   %buf6 : Tensor "f32[1, 64, 54, 54][186624, 1, 3456, 64]cuda:0" = PlaceHolder[target=buf6]
#   %arg6_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %buf8 : Tensor "f32[1, 64, 54, 54][186624, 1, 3456, 64]cuda:0" = PlaceHolder[target=buf8]
#   %arg8_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %convolution_2 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg5_1, %arg6_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_2 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_2,), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg7_1, %arg8_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_3 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_3,), kwargs = {})
#   %cat : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_2, %relu_3], 1), kwargs = {})
#   return %cat
triton_poi_fused_cat_convolution_relu_5 = async_compile.triton('triton_poi_fused_cat_convolution_relu_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4479488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 373248
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 128)
    x1 = xindex // 128
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 64, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (64*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 128, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (64*x1 + ((-64) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-64) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4w/c4w63cf46ydkabwgnqeiondpzppcrxefoqcwtellhblqsfhnkvg7.py
# Topologically Sorted Source Nodes: [conv2d_5, relu_5, conv2d_6, relu_6, input_5, conv2d_7, x_2], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_5 => convolution_5
#   conv2d_6 => convolution_6
#   conv2d_7 => convolution_7
#   input_5 => cat_1
#   relu_5 => relu_5
#   relu_6 => relu_6
#   x_2 => relu_7
# Graph fragment:
#   %buf16 : Tensor "f32[1, 32, 54, 54][93312, 1, 1728, 32]cuda:0" = PlaceHolder[target=buf16]
#   %arg16_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %convolution_5 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_4, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_5 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_5,), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_4, %arg13_1, %arg14_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_6 : Tensor "f32[1, 64, 54, 54][186624, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_6,), kwargs = {})
#   %cat_1 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_5, %relu_6], 1), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 32, 54, 54][93312, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_1, %arg15_1, %arg16_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_7 : Tensor "f32[1, 32, 54, 54][93312, 2916, 54, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_7,), kwargs = {})
#   return %relu_7
triton_poi_fused_cat_convolution_relu_6 = async_compile.triton('triton_poi_fused_cat_convolution_relu_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1119872}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 93312
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nb/cnbjdvlsk6vwyusfpofqbddtyylwuv4s6qnn5mwuxidkblbhhwpc.py
# Topologically Sorted Source Nodes: [conv2d_9], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   conv2d_9 => convolution_9
# Graph fragment:
#   %arg19_1 : Tensor "f32[128, 32, 3, 3][288, 9, 3, 1]cuda:0" = PlaceHolder[target=arg19_1]
#   %convolution_9 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg19_1, %arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf19
triton_poi_fused_convolution_7 = async_compile.triton('triton_poi_fused_convolution_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 294912, 'x': 147456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4096
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 32)
    y1 = yindex // 32
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 32*x2 + 288*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/co/ccoqqwbvdw65464n3bxpyd5hanpghmgawajwf7bwxzjsa2usospw.py
# Topologically Sorted Source Nodes: [conv2d_8, relu_8, conv2d_9, relu_9, input_6], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_8 => convolution_8
#   conv2d_9 => convolution_9
#   input_6 => cat_2
#   relu_8 => relu_8
#   relu_9 => relu_9
# Graph fragment:
#   %buf18 : Tensor "f32[1, 128, 54, 54][373248, 1, 6912, 128]cuda:0" = PlaceHolder[target=buf18]
#   %arg18_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %buf20 : Tensor "f32[1, 128, 54, 54][373248, 1, 6912, 128]cuda:0" = PlaceHolder[target=buf20]
#   %arg20_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %convolution_8 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg17_1, %arg18_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_8 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_8,), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg19_1, %arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_9 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_9,), kwargs = {})
#   %cat_2 : Tensor "f32[1, 256, 54, 54][746496, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_8, %relu_9], 1), kwargs = {})
#   return %cat_2
triton_poi_fused_cat_convolution_relu_8 = async_compile.triton('triton_poi_fused_cat_convolution_relu_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8958976}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 746496
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 256)
    x1 = xindex // 256
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 128, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (128*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 256, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (128*x1 + ((-128) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-128) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tt/cttr3iggyvlawudj3xiuyau64ldkusnnigs7tl2npytuvg4us43b.py
# Topologically Sorted Source Nodes: [conv2d_8, relu_8, conv2d_9, relu_9, input_6, input_7], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.max_pool2d_with_indices]
# Source node to ATen node mapping:
#   conv2d_8 => convolution_8
#   conv2d_9 => convolution_9
#   input_6 => cat_2
#   input_7 => _low_memory_max_pool_with_offsets_1, getitem_2
#   relu_8 => relu_8
#   relu_9 => relu_9
# Graph fragment:
#   %cat_2 : Tensor "f32[1, 256, 54, 54][746496, 1, 13824, 256]cuda:0" = PlaceHolder[target=cat_2]
#   %convolution_8 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg17_1, %arg18_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_8 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_8,), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg19_1, %arg20_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_9 : Tensor "f32[1, 128, 54, 54][373248, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_9,), kwargs = {})
#   %cat_2 : Tensor "f32[1, 256, 54, 54][746496, 2916, 54, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_8, %relu_9], 1), kwargs = {})
#   %_low_memory_max_pool_with_offsets_1 : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool_with_offsets.default](args = (%cat_2, [3, 3], [2, 2], [0, 0], [1, 1], True), kwargs = {})
#   %getitem_2 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=operator.getitem](args = (%_low_memory_max_pool_with_offsets_1, 0), kwargs = {})
#   return %getitem_2
triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_9 = async_compile.triton('triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 8211456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_9(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 186624
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 6912
    x1 = ((xindex // 256) % 27)
    x0 = (xindex % 256)
    x4 = xindex
    tmp0 = (2*x2).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 54, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = (2*x1).to(tl.int32)
    tmp7 = tmp6 >= tmp1
    tmp8 = tmp6 < tmp3
    tmp9 = tmp7 & tmp8
    tmp10 = tmp5 & tmp9
    tmp11 = tl.load(in_ptr0 + (x0 + 512*x1 + 27648*x2), tmp10 & xmask, other=float("-inf"))
    tmp12 = (1 + 2*x1).to(tl.int32)
    tmp13 = tmp12 >= tmp1
    tmp14 = tmp12 < tmp3
    tmp15 = tmp13 & tmp14
    tmp16 = tmp5 & tmp15
    tmp17 = tl.load(in_ptr0 + (256 + x0 + 512*x1 + 27648*x2), tmp16 & xmask, other=float("-inf"))
    tmp18 = tl.maximum(tmp11, tmp17, tl.PropagateNan.ALL)
    tmp19 = (2 + 2*x1).to(tl.int32)
    tmp20 = tmp19 >= tmp1
    tmp21 = tmp19 < tmp3
    tmp22 = tmp20 & tmp21
    tmp23 = tmp5 & tmp22
    tmp24 = tl.load(in_ptr0 + (512 + x0 + 512*x1 + 27648*x2), tmp23 & xmask, other=float("-inf"))
    tmp25 = tl.maximum(tmp18, tmp24, tl.PropagateNan.ALL)
    tmp26 = (1 + 2*x2).to(tl.int32)
    tmp27 = tmp26 >= tmp1
    tmp28 = tmp26 < tmp3
    tmp29 = tmp27 & tmp28
    tmp30 = tmp29 & tmp9
    tmp31 = tl.load(in_ptr0 + (13824 + x0 + 512*x1 + 27648*x2), tmp30 & xmask, other=float("-inf"))
    tmp32 = tl.maximum(tmp25, tmp31, tl.PropagateNan.ALL)
    tmp33 = tmp29 & tmp15
    tmp34 = tl.load(in_ptr0 + (14080 + x0 + 512*x1 + 27648*x2), tmp33 & xmask, other=float("-inf"))
    tmp35 = tl.maximum(tmp32, tmp34, tl.PropagateNan.ALL)
    tmp36 = tmp29 & tmp22
    tmp37 = tl.load(in_ptr0 + (14336 + x0 + 512*x1 + 27648*x2), tmp36 & xmask, other=float("-inf"))
    tmp38 = tl.maximum(tmp35, tmp37, tl.PropagateNan.ALL)
    tmp39 = (2 + 2*x2).to(tl.int32)
    tmp40 = tmp39 >= tmp1
    tmp41 = tmp39 < tmp3
    tmp42 = tmp40 & tmp41
    tmp43 = tmp42 & tmp9
    tmp44 = tl.load(in_ptr0 + (27648 + x0 + 512*x1 + 27648*x2), tmp43 & xmask, other=float("-inf"))
    tmp45 = tl.maximum(tmp38, tmp44, tl.PropagateNan.ALL)
    tmp46 = tmp42 & tmp15
    tmp47 = tl.load(in_ptr0 + (27904 + x0 + 512*x1 + 27648*x2), tmp46 & xmask, other=float("-inf"))
    tmp48 = tl.maximum(tmp45, tmp47, tl.PropagateNan.ALL)
    tmp49 = tmp42 & tmp22
    tmp50 = tl.load(in_ptr0 + (28160 + x0 + 512*x1 + 27648*x2), tmp49 & xmask, other=float("-inf"))
    tmp51 = tl.maximum(tmp48, tmp50, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x4), tmp51, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ik/cikfegfmzqinakkhkiyc7athpefrbpofdxfpmioct3jcxndgs3us.py
# Topologically Sorted Source Nodes: [conv2d_10, x_3], Original ATen: [aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   conv2d_10 => convolution_10
#   x_3 => relu_10
# Graph fragment:
#   %buf23 : Tensor "f32[1, 32, 27, 27][23328, 1, 864, 32]cuda:0" = PlaceHolder[target=buf23]
#   %arg22_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %convolution_10 : Tensor "f32[1, 32, 27, 27][23328, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_2, %arg21_1, %arg22_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_10 : Tensor "f32[1, 32, 27, 27][23328, 729, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_10,), kwargs = {})
#   return %relu_10
triton_poi_fused_convolution_relu_10 = async_compile.triton('triton_poi_fused_convolution_relu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_relu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 280064}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_relu_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 23328
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pj/cpjp5km5mtnzhty454wvib2orv5iq3tgvc6j6xxbtccqndrueope.py
# Topologically Sorted Source Nodes: [conv2d_11, relu_11, conv2d_12, relu_12, input_8], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_11 => convolution_11
#   conv2d_12 => convolution_12
#   input_8 => cat_3
#   relu_11 => relu_11
#   relu_12 => relu_12
# Graph fragment:
#   %buf25 : Tensor "f32[1, 128, 27, 27][93312, 1, 3456, 128]cuda:0" = PlaceHolder[target=buf25]
#   %arg24_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %buf27 : Tensor "f32[1, 128, 27, 27][93312, 1, 3456, 128]cuda:0" = PlaceHolder[target=buf27]
#   %arg26_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %convolution_11 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg23_1, %arg24_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_11 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_11,), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg25_1, %arg26_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_12 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_12,), kwargs = {})
#   %cat_3 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_11, %relu_12], 1), kwargs = {})
#   return %cat_3
triton_poi_fused_cat_convolution_relu_11 = async_compile.triton('triton_poi_fused_cat_convolution_relu_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2240512}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 186624
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 256)
    x1 = xindex // 256
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 128, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (128*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 256, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (128*x1 + ((-128) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-128) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ac/cac55xbdek57wdqokoxbdvk4neoqgycjg7zcalyawnprwbdxti5o.py
# Topologically Sorted Source Nodes: [conv2d_11, relu_11, conv2d_12, relu_12, input_8, conv2d_13, x_4], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_11 => convolution_11
#   conv2d_12 => convolution_12
#   conv2d_13 => convolution_13
#   input_8 => cat_3
#   relu_11 => relu_11
#   relu_12 => relu_12
#   x_4 => relu_13
# Graph fragment:
#   %buf29 : Tensor "f32[1, 48, 27, 27][34992, 1, 1296, 48]cuda:0" = PlaceHolder[target=buf29]
#   %arg28_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %convolution_11 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg23_1, %arg24_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_11 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_11,), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg25_1, %arg26_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_12 : Tensor "f32[1, 128, 27, 27][93312, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_12,), kwargs = {})
#   %cat_3 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_11, %relu_12], 1), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 48, 27, 27][34992, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_3, %arg27_1, %arg28_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_13 : Tensor "f32[1, 48, 27, 27][34992, 729, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_13,), kwargs = {})
#   return %relu_13
triton_poi_fused_cat_convolution_relu_12 = async_compile.triton('triton_poi_fused_cat_convolution_relu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 420096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_12(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 34992
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ad/cad2ekflci3cpfgcpfjcrmccxdbyn7stieumjkc6zxcrpoemmoha.py
# Topologically Sorted Source Nodes: [conv2d_15], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   conv2d_15 => convolution_15
# Graph fragment:
#   %arg31_1 : Tensor "f32[192, 48, 3, 3][432, 9, 3, 1]cuda:0" = PlaceHolder[target=arg31_1]
#   %convolution_15 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_13, %arg31_1, %arg32_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf32
triton_poi_fused_convolution_13 = async_compile.triton('triton_poi_fused_convolution_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 663552, 'x': 331776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_13(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 9216
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 48)
    y1 = yindex // 48
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 48*x2 + 432*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/a5/ca5uoiukb6y3dxhbdiolcir5qj5qabdqzzeflkqamru4vumqxdof.py
# Topologically Sorted Source Nodes: [conv2d_14, relu_14, conv2d_15, relu_15, input_9], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_14 => convolution_14
#   conv2d_15 => convolution_15
#   input_9 => cat_4
#   relu_14 => relu_14
#   relu_15 => relu_15
# Graph fragment:
#   %buf31 : Tensor "f32[1, 192, 27, 27][139968, 1, 5184, 192]cuda:0" = PlaceHolder[target=buf31]
#   %arg30_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %buf33 : Tensor "f32[1, 192, 27, 27][139968, 1, 5184, 192]cuda:0" = PlaceHolder[target=buf33]
#   %arg32_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %convolution_14 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_13, %arg29_1, %arg30_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_14 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_14,), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_13, %arg31_1, %arg32_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_15 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_15,), kwargs = {})
#   %cat_4 : Tensor "f32[1, 384, 27, 27][279936, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_14, %relu_15], 1), kwargs = {})
#   return %cat_4
triton_poi_fused_cat_convolution_relu_14 = async_compile.triton('triton_poi_fused_cat_convolution_relu_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3360768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_14(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 279936
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 384)
    x1 = xindex // 384
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 192, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (192*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 384, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (192*x1 + ((-192) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-192) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/at/catdl3gryavmyzhjbekcd6pxx2rgqalzofyvboqfi2axqd2wb434.py
# Topologically Sorted Source Nodes: [conv2d_17, relu_17, conv2d_18, relu_18, input_10, conv2d_19, x_6], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_17 => convolution_17
#   conv2d_18 => convolution_18
#   conv2d_19 => convolution_19
#   input_10 => cat_5
#   relu_17 => relu_17
#   relu_18 => relu_18
#   x_6 => relu_19
# Graph fragment:
#   %buf41 : Tensor "f32[1, 64, 27, 27][46656, 1, 1728, 64]cuda:0" = PlaceHolder[target=buf41]
#   %arg40_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %convolution_17 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_16, %arg35_1, %arg36_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_17 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_17,), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_16, %arg37_1, %arg38_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_18 : Tensor "f32[1, 192, 27, 27][139968, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_18,), kwargs = {})
#   %cat_5 : Tensor "f32[1, 384, 27, 27][279936, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_17, %relu_18], 1), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_5, %arg39_1, %arg40_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_19 : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_19,), kwargs = {})
#   return %relu_19
triton_poi_fused_cat_convolution_relu_15 = async_compile.triton('triton_poi_fused_cat_convolution_relu_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 560128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_15(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46656
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o4/co4fpqjq6yp2x3g3bpmwvczvypux5xv3rn7so6nrfvu5eeiiqn6k.py
# Topologically Sorted Source Nodes: [conv2d_21], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   conv2d_21 => convolution_21
# Graph fragment:
#   %arg43_1 : Tensor "f32[256, 64, 3, 3][576, 9, 3, 1]cuda:0" = PlaceHolder[target=arg43_1]
#   %convolution_21 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg43_1, %arg44_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf44
triton_poi_fused_convolution_16 = async_compile.triton('triton_poi_fused_convolution_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1179648, 'x': 589824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_16(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 16384
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 64)
    y1 = yindex // 64
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 64*x2 + 576*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/73/c73e5b2lgv6tbtvqxyt6fasl2q33ngqjxwg2fuvjulafrjadrqdf.py
# Topologically Sorted Source Nodes: [conv2d_20, relu_20, conv2d_21, relu_21, input_11], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_20 => convolution_20
#   conv2d_21 => convolution_21
#   input_11 => cat_6
#   relu_20 => relu_20
#   relu_21 => relu_21
# Graph fragment:
#   %buf43 : Tensor "f32[1, 256, 27, 27][186624, 1, 6912, 256]cuda:0" = PlaceHolder[target=buf43]
#   %arg42_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %buf45 : Tensor "f32[1, 256, 27, 27][186624, 1, 6912, 256]cuda:0" = PlaceHolder[target=buf45]
#   %arg44_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %convolution_20 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg41_1, %arg42_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_20 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_20,), kwargs = {})
#   %convolution_21 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg43_1, %arg44_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_21 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_21,), kwargs = {})
#   %cat_6 : Tensor "f32[1, 512, 27, 27][373248, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_20, %relu_21], 1), kwargs = {})
#   return %cat_6
triton_poi_fused_cat_convolution_relu_17 = async_compile.triton('triton_poi_fused_cat_convolution_relu_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4481024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 373248
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
    x1 = xindex // 512
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 256, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (256*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 512, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (256*x1 + ((-256) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-256) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ha/cha42j3utc4aumzhrvlgy5cwd5tw3wmpooiezc7bnndgivoz6woh.py
# Topologically Sorted Source Nodes: [conv2d_20, relu_20, conv2d_21, relu_21, input_11, input_12], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.max_pool2d_with_indices]
# Source node to ATen node mapping:
#   conv2d_20 => convolution_20
#   conv2d_21 => convolution_21
#   input_11 => cat_6
#   input_12 => _low_memory_max_pool_with_offsets_2, getitem_4
#   relu_20 => relu_20
#   relu_21 => relu_21
# Graph fragment:
#   %cat_6 : Tensor "f32[1, 512, 27, 27][373248, 1, 13824, 512]cuda:0" = PlaceHolder[target=cat_6]
#   %convolution_20 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg41_1, %arg42_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_20 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_20,), kwargs = {})
#   %convolution_21 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg43_1, %arg44_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_21 : Tensor "f32[1, 256, 27, 27][186624, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_21,), kwargs = {})
#   %cat_6 : Tensor "f32[1, 512, 27, 27][373248, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_20, %relu_21], 1), kwargs = {})
#   %_low_memory_max_pool_with_offsets_2 : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool_with_offsets.default](args = (%cat_6, [3, 3], [2, 2], [0, 0], [1, 1], True), kwargs = {})
#   %getitem_4 : Tensor "f32[1, 512, 13, 13][86528, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=operator.getitem](args = (%_low_memory_max_pool_with_offsets_2, 0), kwargs = {})
#   return %getitem_4
triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_18 = async_compile.triton('triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3807232}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_18(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 86528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
    x1 = ((xindex // 512) % 13)
    x2 = xindex // 6656
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 1024*x1 + 27648*x2), xmask)
    tmp1 = tl.load(in_ptr0 + (512 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp3 = tl.load(in_ptr0 + (1024 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp5 = tl.load(in_ptr0 + (13824 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp7 = tl.load(in_ptr0 + (14336 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp9 = tl.load(in_ptr0 + (14848 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp11 = tl.load(in_ptr0 + (27648 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp13 = tl.load(in_ptr0 + (28160 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp15 = tl.load(in_ptr0 + (28672 + x0 + 1024*x1 + 27648*x2), xmask)
    tmp2 = tl.maximum(tmp0, tmp1, tl.PropagateNan.ALL)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp10 = tl.maximum(tmp8, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.maximum(tmp10, tmp11, tl.PropagateNan.ALL)
    tmp14 = tl.maximum(tmp12, tmp13, tl.PropagateNan.ALL)
    tmp16 = tl.maximum(tmp14, tmp15, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x3), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pe/cpe55ng3lqdubevpdnapuqqkz42cydlb4pm3cqur7ogm6rt5c4lo.py
# Topologically Sorted Source Nodes: [conv2d_22, x_7], Original ATen: [aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   conv2d_22 => convolution_22
#   x_7 => relu_22
# Graph fragment:
#   %buf48 : Tensor "f32[1, 64, 13, 13][10816, 1, 832, 64]cuda:0" = PlaceHolder[target=buf48]
#   %arg46_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %convolution_22 : Tensor "f32[1, 64, 13, 13][10816, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_4, %arg45_1, %arg46_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_22 : Tensor "f32[1, 64, 13, 13][10816, 169, 13, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_22,), kwargs = {})
#   return %relu_22
triton_poi_fused_convolution_relu_19 = async_compile.triton('triton_poi_fused_convolution_relu_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_relu_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 130048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_relu_19(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6p/c6pcn6p47nv274wibgozscg4tkyn4mmaxkphkc6rne6x54eylb7d.py
# Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13], Original ATen: [aten.convolution, aten.relu, aten.cat]
# Source node to ATen node mapping:
#   conv2d_23 => convolution_23
#   conv2d_24 => convolution_24
#   input_13 => cat_7
#   relu_23 => relu_23
#   relu_24 => relu_24
# Graph fragment:
#   %buf50 : Tensor "f32[1, 256, 13, 13][43264, 1, 3328, 256]cuda:0" = PlaceHolder[target=buf50]
#   %arg48_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %buf52 : Tensor "f32[1, 256, 13, 13][43264, 1, 3328, 256]cuda:0" = PlaceHolder[target=buf52]
#   %arg50_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %convolution_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg47_1, %arg48_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_23,), kwargs = {})
#   %convolution_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg49_1, %arg50_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_24,), kwargs = {})
#   %cat_7 : Tensor "f32[1, 512, 13, 13][86528, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_23, %relu_24], 1), kwargs = {})
#   return %cat_7
triton_poi_fused_cat_convolution_relu_20 = async_compile.triton('triton_poi_fused_cat_convolution_relu_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_convolution_relu_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1040384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_relu_20(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 86528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
    x1 = xindex // 512
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 256, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (256*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 0, tl.int32)
    tmp11 = tl.maximum(tmp10, tmp9, tl.PropagateNan.ALL)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp6, tmp11, tmp12)
    tmp14 = tmp0 >= tmp5
    tmp15 = tl.full([1], 512, tl.int64)
    tmp16 = tmp0 < tmp15
    tmp17 = tl.load(in_ptr2 + (256*x1 + ((-256) + x0)), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.load(in_ptr3 + ((-256) + x0), tmp14 & xmask, eviction_policy='evict_last', other=0.0)
    tmp19 = tmp17 + tmp18
    tmp20 = tl.full([1], 0, tl.int32)
    tmp21 = tl.maximum(tmp20, tmp19, tl.PropagateNan.ALL)
    tmp22 = tl.full(tmp21.shape, 0.0, tmp21.dtype)
    tmp23 = tl.where(tmp14, tmp21, tmp22)
    tmp24 = tl.where(tmp6, tmp13, tmp23)
    tl.store(out_ptr0 + (x2), tmp24, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/da/cda3kcxkvrn6kefeuiibfbi2mfhdwakeqyqokyjnyi2st7snjcoj.py
# Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13, input_15, input_16, input_17], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.mean]
# Source node to ATen node mapping:
#   conv2d_23 => convolution_23
#   conv2d_24 => convolution_24
#   input_13 => cat_7
#   input_15 => convolution_25
#   input_16 => relu_25
#   input_17 => mean
#   relu_23 => relu_23
#   relu_24 => relu_24
# Graph fragment:
#   %buf54 : Tensor "f32[1, 1000, 13, 13][169000, 1, 13000, 1000]cuda:0" = PlaceHolder[target=buf54]
#   %arg52_1 : Tensor "f32[1000][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %convolution_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg47_1, %arg48_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_23,), kwargs = {})
#   %convolution_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg49_1, %arg50_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_24,), kwargs = {})
#   %cat_7 : Tensor "f32[1, 512, 13, 13][86528, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_23, %relu_24], 1), kwargs = {})
#   %convolution_25 : Tensor "f32[1, 1000, 13, 13][169000, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_7, %arg51_1, %arg52_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_25 : Tensor "f32[1, 1000, 13, 13][169000, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_25,), kwargs = {})
#   %mean : Tensor "f32[1, 1000, 1, 1][1000, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_25, [-1, -2], True), kwargs = {})
#   return %buf55
triton_red_fused_cat_convolution_mean_relu_21 = async_compile.triton('triton_red_fused_cat_convolution_mean_relu_21', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_cat_convolution_mean_relu_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 696000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_cat_convolution_mean_relu_21(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2000
    r0_numel = 85
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 1000
    x0 = (xindex % 1000)
    _tmp11 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 85*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 169, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 1000*(((r0_2 + 85*x1) % 169))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (tl.broadcast_to(x0, [XBLOCK, R0_BLOCK])), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
        tmp5 = tmp3 + tmp4
        tmp6 = tl.full([1, 1], 0, tl.int32)
        tmp7 = tl.maximum(tmp6, tmp5, tl.PropagateNan.ALL)
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
        tmp12 = _tmp11 + tmp10
        _tmp11 = tl.where(r0_mask & xmask, tmp12, _tmp11)
    tmp11 = tl.sum(_tmp11, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/px/cpxnohhtguha2qnrbwjcef4clzkyrgkwwgk5o6qcuy723qs4l5qp.py
# Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13, input_15, input_16, input_17], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.mean]
# Source node to ATen node mapping:
#   conv2d_23 => convolution_23
#   conv2d_24 => convolution_24
#   input_13 => cat_7
#   input_15 => convolution_25
#   input_16 => relu_25
#   input_17 => mean
#   relu_23 => relu_23
#   relu_24 => relu_24
# Graph fragment:
#   %buf55 : Tensor "f32[1, 1000, 1, 1, 2][2000, 1, 2000, 2000, 1000]cuda:0" = PlaceHolder[target=buf55]
#   %buf56 : Tensor "f32[1, 1000, 1, 1][1000, 1, 1000, 1000]cuda:0" = PlaceHolder[target=buf56]
#   %convolution_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg47_1, %arg48_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_23 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_23,), kwargs = {})
#   %convolution_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_22, %arg49_1, %arg50_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_24 : Tensor "f32[1, 256, 13, 13][43264, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_24,), kwargs = {})
#   %cat_7 : Tensor "f32[1, 512, 13, 13][86528, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_23, %relu_24], 1), kwargs = {})
#   %convolution_25 : Tensor "f32[1, 1000, 13, 13][169000, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_7, %arg51_1, %arg52_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_25 : Tensor "f32[1, 1000, 13, 13][169000, 169, 13, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_25,), kwargs = {})
#   %mean : Tensor "f32[1, 1000, 1, 1][1000, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_25, [-1, -2], True), kwargs = {})
#   return %buf56,%mean
triton_per_fused_cat_convolution_mean_relu_22 = async_compile.triton('triton_per_fused_cat_convolution_mean_relu_22', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cat_convolution_mean_relu_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 16000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cat_convolution_mean_relu_22(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1000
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
    tmp0 = tl.load(in_ptr0 + (x0 + 1000*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 169.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1 = args
        args.clear()
        assert_size_stride(arg0_1, (96, 3, 7, 7), (147, 49, 7, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((96, 3, 7, 7), (147, 1, 21, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg0_1, buf0, 288, 49, stream=raw_stream0)
            del arg0_1
            assert_size_stride(arg2_1, (1, 3, 224, 224), (3, 1, 672, 3), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf1 = extern_kernels.convolution(arg2_1, buf0, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf1, (1, 96, 109, 109), (1140576, 1, 10464, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg2_1
            del buf0
            assert_size_stride(arg1_1, (96, ), (1, ), 'input')
            buf2 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [input_1, input_2], Original ATen: [aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_relu_1.run(buf2, arg1_1, 1140576, stream=raw_stream0)
            del arg1_1
            buf3 = empty_strided_cuda((1, 96, 54, 54), (279936, 1, 5184, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, input_2, input_3], Original ATen: [aten.convolution, aten.relu, aten.max_pool2d_with_indices]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_max_pool2d_with_indices_relu_2.run(buf2, buf3, 279936, stream=raw_stream0)
            del buf2
            assert_size_stride(arg3_1, (16, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_1], Original ATen: [aten.convolution]
            buf4 = extern_kernels.convolution(buf3, arg3_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf4, (1, 16, 54, 54), (46656, 1, 864, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg3_1
            assert_size_stride(arg4_1, (16, ), (1, ), 'input')
            buf5 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [conv2d_1, x], Original ATen: [aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_relu_3.run(buf5, arg4_1, 46656, stream=raw_stream0)
            del arg4_1
            assert_size_stride(arg5_1, (64, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_2], Original ATen: [aten.convolution]
            buf6 = extern_kernels.convolution(buf5, arg5_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf6, (1, 64, 54, 54), (186624, 1, 3456, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg5_1
            assert_size_stride(arg7_1, (64, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf7 = empty_strided_cuda((64, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_3], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(arg7_1, buf7, 1024, 9, stream=raw_stream0)
            del arg7_1
            # Topologically Sorted Source Nodes: [conv2d_3], Original ATen: [aten.convolution]
            buf8 = extern_kernels.convolution(buf5, buf7, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf8, (1, 64, 54, 54), (186624, 1, 3456, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf5
            assert_size_stride_grouped((arg6_1, arg8_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf9 = empty_strided_cuda((1, 128, 54, 54), (373248, 1, 6912, 128), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_2, relu_2, conv2d_3, relu_3, input_4], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_5.run(buf6, arg6_1, buf8, arg8_1, buf9, 373248, stream=raw_stream0)
            del arg6_1
            del arg8_1
            del buf6
            del buf8
            assert_size_stride(arg9_1, (16, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_2, relu_2, conv2d_3, relu_3, input_4, conv2d_4], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf10 = extern_kernels.convolution(buf9, arg9_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf10, (1, 16, 54, 54), (46656, 1, 864, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg9_1
            assert_size_stride(arg10_1, (16, ), (1, ), 'input')
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [conv2d_2, relu_2, conv2d_3, relu_3, input_4, conv2d_4, x_1], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_relu_3.run(buf11, arg10_1, 46656, stream=raw_stream0)
            del arg10_1
            assert_size_stride(arg11_1, (64, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_5], Original ATen: [aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 64, 54, 54), (186624, 1, 3456, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            assert_size_stride(arg13_1, (64, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf13 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [conv2d_6], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_4.run(arg13_1, buf13, 1024, 9, stream=raw_stream0)
            del arg13_1
            # Topologically Sorted Source Nodes: [conv2d_6], Original ATen: [aten.convolution]
            buf14 = extern_kernels.convolution(buf11, buf13, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 64, 54, 54), (186624, 1, 3456, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf11
            del buf13
            assert_size_stride_grouped((arg12_1, arg14_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf15 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [conv2d_5, relu_5, conv2d_6, relu_6, input_5], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_5.run(buf12, arg12_1, buf14, arg14_1, buf15, 373248, stream=raw_stream0)
            del arg12_1
            del arg14_1
            del buf12
            assert_size_stride(arg15_1, (32, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_5, relu_5, conv2d_6, relu_6, input_5, conv2d_7], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf16 = extern_kernels.convolution(buf15, arg15_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf16, (1, 32, 54, 54), (93312, 1, 1728, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg15_1
            del buf15
            assert_size_stride(arg16_1, (32, ), (1, ), 'input')
            buf17 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [conv2d_5, relu_5, conv2d_6, relu_6, input_5, conv2d_7, x_2], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_6.run(buf17, arg16_1, 93312, stream=raw_stream0)
            del arg16_1
            assert_size_stride(arg17_1, (128, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_8], Original ATen: [aten.convolution]
            buf18 = extern_kernels.convolution(buf17, arg17_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf18, (1, 128, 54, 54), (373248, 1, 6912, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg17_1
            assert_size_stride(arg19_1, (128, 32, 3, 3), (288, 9, 3, 1), 'input')
            buf19 = empty_strided_cuda((128, 32, 3, 3), (288, 1, 96, 32), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_9], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(arg19_1, buf19, 4096, 9, stream=raw_stream0)
            del arg19_1
            # Topologically Sorted Source Nodes: [conv2d_9], Original ATen: [aten.convolution]
            buf20 = extern_kernels.convolution(buf17, buf19, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf20, (1, 128, 54, 54), (373248, 1, 6912, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del buf17
            assert_size_stride_grouped((arg18_1, arg20_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf21 = empty_strided_cuda((1, 256, 54, 54), (746496, 1, 13824, 256), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_8, relu_8, conv2d_9, relu_9, input_6], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_8.run(buf18, arg18_1, buf20, arg20_1, buf21, 746496, stream=raw_stream0)
            del arg18_1
            del arg20_1
            del buf18
            buf22 = reinterpret_tensor(buf14, (1, 256, 27, 27), (186624, 1, 6912, 256), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [conv2d_8, relu_8, conv2d_9, relu_9, input_6, input_7], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.max_pool2d_with_indices]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_9.run(buf21, buf22, 186624, stream=raw_stream0)
            del buf21
            assert_size_stride(arg21_1, (32, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_10], Original ATen: [aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 32, 27, 27), (23328, 1, 864, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            assert_size_stride(arg22_1, (32, ), (1, ), 'input')
            buf24 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [conv2d_10, x_3], Original ATen: [aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_relu_10.run(buf24, arg22_1, 23328, stream=raw_stream0)
            del arg22_1
            assert_size_stride(arg23_1, (128, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_11], Original ATen: [aten.convolution]
            buf25 = extern_kernels.convolution(buf24, arg23_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf25, (1, 128, 27, 27), (93312, 1, 3456, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg23_1
            assert_size_stride(arg25_1, (128, 32, 3, 3), (288, 9, 3, 1), 'input')
            buf26 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [conv2d_12], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_7.run(arg25_1, buf26, 4096, 9, stream=raw_stream0)
            del arg25_1
            # Topologically Sorted Source Nodes: [conv2d_12], Original ATen: [aten.convolution]
            buf27 = extern_kernels.convolution(buf24, buf26, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (1, 128, 27, 27), (93312, 1, 3456, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del buf24
            del buf26
            assert_size_stride_grouped((arg24_1, arg26_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf28 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [conv2d_11, relu_11, conv2d_12, relu_12, input_8], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_11.run(buf25, arg24_1, buf27, arg26_1, buf28, 186624, stream=raw_stream0)
            del arg24_1
            del arg26_1
            del buf25
            del buf27
            assert_size_stride(arg27_1, (48, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_11, relu_11, conv2d_12, relu_12, input_8, conv2d_13], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf29 = extern_kernels.convolution(buf28, arg27_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 48, 27, 27), (34992, 1, 1296, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg27_1
            del buf28
            assert_size_stride(arg28_1, (48, ), (1, ), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [conv2d_11, relu_11, conv2d_12, relu_12, input_8, conv2d_13, x_4], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_12.run(buf30, arg28_1, 34992, stream=raw_stream0)
            del arg28_1
            assert_size_stride(arg29_1, (192, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_14], Original ATen: [aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg29_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf31, (1, 192, 27, 27), (139968, 1, 5184, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg29_1
            assert_size_stride(arg31_1, (192, 48, 3, 3), (432, 9, 3, 1), 'input')
            buf32 = empty_strided_cuda((192, 48, 3, 3), (432, 1, 144, 48), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_15], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_13.run(arg31_1, buf32, 9216, 9, stream=raw_stream0)
            del arg31_1
            # Topologically Sorted Source Nodes: [conv2d_15], Original ATen: [aten.convolution]
            buf33 = extern_kernels.convolution(buf30, buf32, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf33, (1, 192, 27, 27), (139968, 1, 5184, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del buf30
            assert_size_stride_grouped((arg30_1, arg32_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf34 = reinterpret_tensor(buf3, (1, 384, 27, 27), (279936, 1, 10368, 384), 0); del buf3  # reuse
            # Topologically Sorted Source Nodes: [conv2d_14, relu_14, conv2d_15, relu_15, input_9], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_14.run(buf31, arg30_1, buf33, arg32_1, buf34, 279936, stream=raw_stream0)
            del arg30_1
            del arg32_1
            del buf31
            del buf33
            assert_size_stride(arg33_1, (48, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_14, relu_14, conv2d_15, relu_15, input_9, conv2d_16], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf35 = extern_kernels.convolution(buf34, arg33_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 48, 27, 27), (34992, 1, 1296, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg33_1
            assert_size_stride(arg34_1, (48, ), (1, ), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [conv2d_14, relu_14, conv2d_15, relu_15, input_9, conv2d_16, x_5], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_12.run(buf36, arg34_1, 34992, stream=raw_stream0)
            del arg34_1
            assert_size_stride(arg35_1, (192, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_17], Original ATen: [aten.convolution]
            buf37 = extern_kernels.convolution(buf36, arg35_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf37, (1, 192, 27, 27), (139968, 1, 5184, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg35_1
            assert_size_stride(arg37_1, (192, 48, 3, 3), (432, 9, 3, 1), 'input')
            buf38 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [conv2d_18], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_13.run(arg37_1, buf38, 9216, 9, stream=raw_stream0)
            del arg37_1
            # Topologically Sorted Source Nodes: [conv2d_18], Original ATen: [aten.convolution]
            buf39 = extern_kernels.convolution(buf36, buf38, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf39, (1, 192, 27, 27), (139968, 1, 5184, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del buf36
            del buf38
            assert_size_stride_grouped((arg36_1, arg38_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf40 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [conv2d_17, relu_17, conv2d_18, relu_18, input_10], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_14.run(buf37, arg36_1, buf39, arg38_1, buf40, 279936, stream=raw_stream0)
            del arg36_1
            del arg38_1
            del buf37
            del buf39
            assert_size_stride(arg39_1, (64, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_17, relu_17, conv2d_18, relu_18, input_10, conv2d_19], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf41 = extern_kernels.convolution(buf40, arg39_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf41, (1, 64, 27, 27), (46656, 1, 1728, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg39_1
            del buf40
            assert_size_stride(arg40_1, (64, ), (1, ), 'input')
            buf42 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [conv2d_17, relu_17, conv2d_18, relu_18, input_10, conv2d_19, x_6], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_15.run(buf42, arg40_1, 46656, stream=raw_stream0)
            del arg40_1
            assert_size_stride(arg41_1, (256, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_20], Original ATen: [aten.convolution]
            buf43 = extern_kernels.convolution(buf42, arg41_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf43, (1, 256, 27, 27), (186624, 1, 6912, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            assert_size_stride(arg43_1, (256, 64, 3, 3), (576, 9, 3, 1), 'input')
            buf44 = empty_strided_cuda((256, 64, 3, 3), (576, 1, 192, 64), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_21], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_16.run(arg43_1, buf44, 16384, 9, stream=raw_stream0)
            del arg43_1
            # Topologically Sorted Source Nodes: [conv2d_21], Original ATen: [aten.convolution]
            buf45 = extern_kernels.convolution(buf42, buf44, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 256, 27, 27), (186624, 1, 6912, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del buf42
            assert_size_stride_grouped((arg42_1, arg44_1), ((256, ), (256, )), ((1, ), (1, )), 'input')
            buf46 = reinterpret_tensor(buf20, (1, 512, 27, 27), (373248, 1, 13824, 512), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [conv2d_20, relu_20, conv2d_21, relu_21, input_11], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_17.run(buf43, arg42_1, buf45, arg44_1, buf46, 373248, stream=raw_stream0)
            del arg42_1
            del arg44_1
            del buf43
            del buf45
            buf47 = empty_strided_cuda((1, 512, 13, 13), (86528, 1, 6656, 512), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_20, relu_20, conv2d_21, relu_21, input_11, input_12], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.max_pool2d_with_indices]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_max_pool2d_with_indices_relu_18.run(buf46, buf47, 86528, stream=raw_stream0)
            del buf46
            assert_size_stride(arg45_1, (64, 512, 1, 1), (512, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_22], Original ATen: [aten.convolution]
            buf48 = extern_kernels.convolution(buf47, arg45_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf48, (1, 64, 13, 13), (10816, 1, 832, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg45_1
            assert_size_stride(arg46_1, (64, ), (1, ), 'input')
            buf49 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [conv2d_22, x_7], Original ATen: [aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_relu_19.run(buf49, arg46_1, 10816, stream=raw_stream0)
            del arg46_1
            assert_size_stride(arg47_1, (256, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_23], Original ATen: [aten.convolution]
            buf50 = extern_kernels.convolution(buf49, arg47_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf50, (1, 256, 13, 13), (43264, 1, 3328, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg47_1
            assert_size_stride(arg49_1, (256, 64, 3, 3), (576, 9, 3, 1), 'input')
            buf51 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [conv2d_24], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_16.run(arg49_1, buf51, 16384, 9, stream=raw_stream0)
            del arg49_1
            # Topologically Sorted Source Nodes: [conv2d_24], Original ATen: [aten.convolution]
            buf52 = extern_kernels.convolution(buf49, buf51, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf52, (1, 256, 13, 13), (43264, 1, 3328, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del buf49
            del buf51
            assert_size_stride_grouped((arg48_1, arg50_1), ((256, ), (256, )), ((1, ), (1, )), 'input')
            buf53 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13], Original ATen: [aten.convolution, aten.relu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_relu_20.run(buf50, arg48_1, buf52, arg50_1, buf53, 86528, stream=raw_stream0)
            del arg48_1
            del arg50_1
            del buf50
            del buf52
            assert_size_stride(arg51_1, (1000, 512, 1, 1), (512, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13, input_15], Original ATen: [aten.convolution, aten.relu, aten.cat]
            buf54 = extern_kernels.convolution(buf53, arg51_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf54, (1, 1000, 13, 13), (169000, 1, 13000, 1000), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            del buf53
            assert_size_stride(arg52_1, (1000, ), (1, ), 'input')
            buf55 = empty_strided_cuda((1, 1000, 1, 1, 2), (2000, 1, 2000, 2000, 1000), torch.float32)
            # Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13, input_15, input_16, input_17], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_cat_convolution_mean_relu_21.run(buf54, arg52_1, buf55, 2000, 85, stream=raw_stream0)
            del arg52_1
            del buf54
            buf56 = empty_strided_cuda((1, 1000, 1, 1), (1000, 1, 1000, 1000), torch.float32)
            buf57 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [conv2d_23, relu_23, conv2d_24, relu_24, input_13, input_15, input_16, input_17], Original ATen: [aten.convolution, aten.relu, aten.cat, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cat_convolution_mean_relu_22.run(buf57, buf55, 1000, 2, stream=raw_stream0)
            del buf55
        return (reinterpret_tensor(buf57, (1, 1000), (1000, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((96, 3, 7, 7), (147, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (3, 1, 672, 3), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((16, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((64, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((64, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((16, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((64, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((64, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((32, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((128, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((128, 32, 3, 3), (288, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((32, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((128, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((128, 32, 3, 3), (288, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((48, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((192, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((192, 48, 3, 3), (432, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((48, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((192, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((192, 48, 3, 3), (432, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((64, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((256, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((64, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((256, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((1000, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

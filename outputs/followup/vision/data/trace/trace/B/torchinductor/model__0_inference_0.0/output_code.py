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


# kernel path: /artifact/work/vision-follow/cache/j6/cj66tktkldrhtvpmo7ywmp2irzdxtpij3p5d7p4rs2afvfnohtyx.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg1_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf0
triton_poi_fused_convolution_0 = async_compile.triton('triton_poi_fused_convolution_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 65536}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 451584, 'x': 602112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3
    xnumel = 50176
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 50176*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/v3/cv3h5vvcmlk54dxtjwvvzkf5e3cco5b5xg6zppuzhguentfqkh4u.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[24, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 5184, 'x': 2592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 72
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


# kernel path: /artifact/work/vision-follow/cache/vv/cvvnjfu2qhv5g4rooqzxy4t4efvluxdnhvsfv3vmuetzswkjxu6z.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_3 => relu
# Graph fragment:
#   %convolution : Tensor "f32[1, 24, 112, 112][301056, 1, 2688, 24]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %unsqueeze : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_1,), kwargs = {})
#   return %relu
triton_poi_fused__native_batch_norm_legit_no_training_relu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3613056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 24)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/at/cat4jrdrkdyos76rf7bg5dbzt3mn6e7cu4lbiechtw7qj5gnedpn.py
# Topologically Sorted Source Nodes: [input_2, input_3, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.max_pool2d_with_indices]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_3 => relu
#   x => _low_memory_max_pool_with_offsets
# Graph fragment:
#   %relu : Tensor "f32[1, 24, 112, 112][301056, 1, 2688, 24]cuda:0" = PlaceHolder[target=relu]
#   %unsqueeze : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[1, 24, 112, 112][301056, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_1,), kwargs = {})
#   %_low_memory_max_pool_with_offsets : [num_users=1] = call_function[target=torch.ops.prims._low_memory_max_pool_with_offsets.default](args = (%relu, [3, 3], [2, 2], [1, 1], [1, 1], False), kwargs = {})
#   return %getitem
triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3311616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_3(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 1344
    x1 = ((xindex // 24) % 56)
    x0 = (xindex % 24)
    x4 = xindex
    tmp0 = ((-1) + 2*x2).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = tl.full([1], 112, tl.int64)
    tmp4 = tmp0 < tmp3
    tmp5 = tmp2 & tmp4
    tmp6 = ((-1) + 2*x1).to(tl.int32)
    tmp7 = tmp6 >= tmp1
    tmp8 = tmp6 < tmp3
    tmp9 = tmp7 & tmp8
    tmp10 = tmp5 & tmp9
    tmp11 = tl.load(in_ptr0 + ((-2712) + x0 + 48*x1 + 5376*x2), tmp10 & xmask, other=float("-inf"))
    tmp12 = (2*x1).to(tl.int32)
    tmp13 = tmp12 >= tmp1
    tmp14 = tmp12 < tmp3
    tmp15 = tmp13 & tmp14
    tmp16 = tmp5 & tmp15
    tmp17 = tl.load(in_ptr0 + ((-2688) + x0 + 48*x1 + 5376*x2), tmp16 & xmask, other=float("-inf"))
    tmp18 = tl.maximum(tmp11, tmp17, tl.PropagateNan.ALL)
    tmp19 = (1 + 2*x1).to(tl.int32)
    tmp20 = tmp19 >= tmp1
    tmp21 = tmp19 < tmp3
    tmp22 = tmp20 & tmp21
    tmp23 = tmp5 & tmp22
    tmp24 = tl.load(in_ptr0 + ((-2664) + x0 + 48*x1 + 5376*x2), tmp23 & xmask, other=float("-inf"))
    tmp25 = tl.maximum(tmp18, tmp24, tl.PropagateNan.ALL)
    tmp26 = (2*x2).to(tl.int32)
    tmp27 = tmp26 >= tmp1
    tmp28 = tmp26 < tmp3
    tmp29 = tmp27 & tmp28
    tmp30 = tmp29 & tmp9
    tmp31 = tl.load(in_ptr0 + ((-24) + x0 + 48*x1 + 5376*x2), tmp30 & xmask, other=float("-inf"))
    tmp32 = tl.maximum(tmp25, tmp31, tl.PropagateNan.ALL)
    tmp33 = tmp29 & tmp15
    tmp34 = tl.load(in_ptr0 + (x0 + 48*x1 + 5376*x2), tmp33 & xmask, other=float("-inf"))
    tmp35 = tl.maximum(tmp32, tmp34, tl.PropagateNan.ALL)
    tmp36 = tmp29 & tmp22
    tmp37 = tl.load(in_ptr0 + (24 + x0 + 48*x1 + 5376*x2), tmp36 & xmask, other=float("-inf"))
    tmp38 = tl.maximum(tmp35, tmp37, tl.PropagateNan.ALL)
    tmp39 = (1 + 2*x2).to(tl.int32)
    tmp40 = tmp39 >= tmp1
    tmp41 = tmp39 < tmp3
    tmp42 = tmp40 & tmp41
    tmp43 = tmp42 & tmp9
    tmp44 = tl.load(in_ptr0 + (2664 + x0 + 48*x1 + 5376*x2), tmp43 & xmask, other=float("-inf"))
    tmp45 = tl.maximum(tmp38, tmp44, tl.PropagateNan.ALL)
    tmp46 = tmp42 & tmp15
    tmp47 = tl.load(in_ptr0 + (2688 + x0 + 48*x1 + 5376*x2), tmp46 & xmask, other=float("-inf"))
    tmp48 = tl.maximum(tmp45, tmp47, tl.PropagateNan.ALL)
    tmp49 = tmp42 & tmp22
    tmp50 = tl.load(in_ptr0 + (2712 + x0 + 48*x1 + 5376*x2), tmp49 & xmask, other=float("-inf"))
    tmp51 = tl.maximum(tmp48, tmp50, tl.PropagateNan.ALL)
    tl.store(out_ptr0 + (x4), tmp51, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/7n/c7ntutke7ybj5aucw42aouglal2jhgvfixdrjwkv2zvmp5pjd5rx.py
# Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 24, 28, 28][18816, 1, 672, 24]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %unsqueeze_8 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 24, 28, 28][18816, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_2 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 24, 28, 28][18816, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 24, 28, 28][18816, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_3 : Tensor "f32[1, 24, 28, 28][18816, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   return %add_3
triton_poi_fused__native_batch_norm_legit_no_training_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 226176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 24)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/xi/cxirn33hlvno7jcrw2wc7imxqdkusbz3zqddnpqrkqpxsvykboq5.py
# Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_10 => add_6, add_7, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_11 => relu_2
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 58, 56, 56][181888, 1, 3248, 58]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg17_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %unsqueeze_24 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 58, 56, 56][181888, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %add_6 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 58, 56, 56][181888, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 58, 56, 56][181888, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg20_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_7 : Tensor "f32[1, 58, 56, 56][181888, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   %relu_2 : Tensor "f32[1, 58, 56, 56][181888, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_7,), kwargs = {})
#   return %relu_2
triton_poi_fused__native_batch_norm_legit_no_training_relu_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2183584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 181888
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 58)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/4b/c4bqhjf4bi4ahetshchcij7drhg5hovslemd2xbpq7iqocs2olrg.py
# Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_13 => add_8, add_9, mul_8, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg22_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %arg25_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %unsqueeze_32 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg22_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %add_8 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg23_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg25_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_9 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %unsqueeze_39), kwargs = {})
#   return %add_9
triton_poi_fused__native_batch_norm_legit_no_training_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 546592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 58)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/wr/cwrdwvw3luwauzdtkjhiccmvirkjuzt2tkkjw7qelx7qtdnbbhww.py
# Topologically Sorted Source Nodes: [input_7, input_8, input_15, input_16, stack], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
# Source node to ATen node mapping:
#   input_15 => add_10, add_11, mul_10, mul_11, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   input_16 => relu_3
#   input_7 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   input_8 => relu_1
#   stack => cat
# Graph fragment:
#   %convolution_2 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_2]
#   %arg12_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg14_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %convolution_5 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg27_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %unsqueeze_16 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_4 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_23), kwargs = {})
#   %relu_1 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_5,), kwargs = {})
#   %unsqueeze_40 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg27_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_41), kwargs = {})
#   %add_10 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_11 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_47), kwargs = {})
#   %relu_3 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_11,), kwargs = {})
#   %cat : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_1, %relu_3], 2), kwargs = {})
#   return %cat
triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1093184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 90944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 1624
    x3 = (xindex % 1624)
    x0 = (xindex % 58)
    x4 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 28, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x3 + 1624*(x2)), tmp6 & xmask, other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 - tmp8
    tmp10 = tl.load(in_ptr2 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 1e-05, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp9 * tmp13
    tmp15 = tl.load(in_ptr3 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.load(in_ptr4 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.full([1], 0, tl.int32)
    tmp20 = tl.maximum(tmp19, tmp18, tl.PropagateNan.ALL)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 56, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr5 + (x3 + 1624*((-28) + x2)), tmp23 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr6 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tl.load(in_ptr7 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 1e-05, tl.float32)
    tmp31 = tmp29 + tmp30
    tmp32 = libdevice.rsqrt(tmp31)
    tmp33 = tmp28 * tmp32
    tmp34 = tl.load(in_ptr8 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.load(in_ptr9 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp35 + tmp36
    tmp38 = tl.full([1], 0, tl.int32)
    tmp39 = tl.maximum(tmp38, tmp37, tl.PropagateNan.ALL)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tl.store(out_ptr0 + (x4), tmp42, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/wt/cwtltpewka7ovka67rps7yuzuf3sw3m2tnsipa6jho6pormjnxht.py
# Topologically Sorted Source Nodes: [stack, input_17, chunk, input_18], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk => split
#   input_17 => view_1
#   input_18 => convolution_6
#   stack => view
# Graph fragment:
#   %cat : Tensor "f32[1, 58, 56, 28][90944, 1, 1624, 58]cuda:0" = PlaceHolder[target=cat]
#   %view : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_1 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 116, 28, 28]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 58, 1), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_3, %arg31_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf14
triton_poi_fused_convolution_split_stack_view_8 = async_compile.triton('triton_poi_fused_convolution_split_stack_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 1024}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_split_stack_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 363776, 'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_split_stack_view_8(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 58
    xnumel = 784
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (29 + 58*x1 + 45472*((y0 % 2)) + (y0 // 2)), xmask & ymask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (y0 + 58*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/yt/cyttffz2ztngrbt6iqbezpm54kple4z3ypbotvpg7nt2xykn2pbj.py
# Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_19 => add_12, add_13, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_20 => relu_4
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg32_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %unsqueeze_48 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_49), kwargs = {})
#   %add_12 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg33_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_13 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   %relu_4 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_13,), kwargs = {})
#   return %relu_4
triton_poi_fused__native_batch_norm_legit_no_training_relu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 546592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 58)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/mw/cmw2qd4nnffqox5e2b6i23a2iizp2dapimvldir5mjees2rykfbm.py
# Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk => split
#   input_17 => view_1
#   input_24 => add_16, add_17, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_25 => relu_5
#   stack => view
#   stack_1 => cat_1
# Graph fragment:
#   %cat : Tensor "f32[1, 58, 56, 28][90944, 1, 1624, 58]cuda:0" = PlaceHolder[target=cat]
#   %convolution_8 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg42_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %arg45_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %view : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_1 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 116, 28, 28]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 58, 1), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_16 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %relu_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_17,), kwargs = {})
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_2, %relu_5], 2), kwargs = {})
#   return %cat_1
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 2048}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 181888, 'x': 728480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 58
    xnumel = 1568
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 28
    x1 = (xindex % 28)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 28, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (58*x1 + 1624*(x2) + 45472*((y0 % 2)) + (y0 // 2)), tmp6 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 56, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 58*x1 + 1624*((-28) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 1568*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/af/cafieefrbrk2ujodhjdsvn3zlmneboeld4vie5ij4qumwiscn5ln.py
# Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_27], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk => split
#   chunk_1 => split_1
#   input_17 => view_1
#   input_24 => add_16, add_17, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_25 => relu_5
#   input_26 => view_3
#   input_27 => convolution_9
#   stack => view
#   stack_1 => cat_1, view_2
# Graph fragment:
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %view : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_1 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 116, 28, 28]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 58, 1), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_16 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %relu_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_17,), kwargs = {})
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_2, %relu_5], 2), kwargs = {})
#   %view_2 : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_3 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [1, 116, 28, 28]), kwargs = {})
#   %split_1 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_3, 58, 1), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_5, %arg46_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf21
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 1024}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 363776, 'x': 181888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 58
    xnumel = 784
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (45472 + x1 + 784*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 58*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/rs/crskzw47zqy4yc5gccigdxodrdygyppakixlwm2jjc2gysscxnks.py
# Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk => split
#   chunk_1 => split_1
#   input_17 => view_1
#   input_24 => add_16, add_17, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_25 => relu_5
#   input_26 => view_3
#   input_33 => add_22, add_23, mul_22, mul_23, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_34 => relu_7
#   stack => view
#   stack_1 => cat_1, view_2
#   stack_2 => cat_2
# Graph fragment:
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %convolution_11 : Tensor "f32[1, 58, 28, 28][45472, 1, 1624, 58]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg57_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %arg58_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %arg59_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[58][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %view : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_1 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 116, 28, 28]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 58, 1), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_16 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %relu_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_17,), kwargs = {})
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_2, %relu_5], 2), kwargs = {})
#   %view_2 : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_3 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [1, 116, 28, 28]), kwargs = {})
#   %split_1 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_3, 58, 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_22 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg58_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg60_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_23 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_95), kwargs = {})
#   %relu_7 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_23,), kwargs = {})
#   %cat_2 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_4, %relu_7], 2), kwargs = {})
#   return %cat_2
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 2048}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 181888, 'x': 1092256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 58
    xnumel = 1568
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 28
    x1 = (xindex % 28)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 28, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x1 + 28*(x2) + 784*y0), tmp6 & xmask & ymask, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 56, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 58*x1 + 1624*((-28) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 1568*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/w6/cw6n5jc7zb6z6pbltlkxxggljnlwwfvz5fdorubhmapqf3k3xhby.py
# Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_42, input_43, stack_3, input_44, input_45, input_50], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk => split
#   chunk_1 => split_1
#   chunk_2 => split_2
#   input_17 => view_1
#   input_24 => add_16, add_17, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_25 => relu_5
#   input_26 => view_3
#   input_33 => add_22, add_23, mul_22, mul_23, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_34 => relu_7
#   input_35 => view_5
#   input_42 => add_28, add_29, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   input_43 => relu_9
#   input_44 => view_7
#   input_45 => convolution_15
#   input_50 => convolution_17
#   stack => view
#   stack_1 => cat_1, view_2
#   stack_2 => cat_2, view_4
#   stack_3 => cat_3, view_6
# Graph fragment:
#   %cat_3 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0" = PlaceHolder[target=cat_3]
#   %view : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_1 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view, [1, 116, 28, 28]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_1, 58, 1), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_16 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_17 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %relu_5 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_17,), kwargs = {})
#   %cat_1 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_2, %relu_5], 2), kwargs = {})
#   %view_2 : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_3 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_2, [1, 116, 28, 28]), kwargs = {})
#   %split_1 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_3, 58, 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_22 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg58_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg60_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_23 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_95), kwargs = {})
#   %relu_7 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_23,), kwargs = {})
#   %cat_2 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_4, %relu_7], 2), kwargs = {})
#   %view_4 : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_5 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [1, 116, 28, 28]), kwargs = {})
#   %split_2 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_5, 58, 1), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_28 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[58][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg74_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_29 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[58, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg75_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[58, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_29 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_119), kwargs = {})
#   %relu_9 : Tensor "f32[1, 58, 28, 28][45472, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_29,), kwargs = {})
#   %cat_3 : Tensor "f32[1, 58, 56, 28][90944, 1568, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_6, %relu_9], 2), kwargs = {})
#   %view_6 : Tensor "f32[1, 58, 2, 28, 28][90944, 1568, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [1, 58, 2, 28, 28]), kwargs = {})
#   %view_7 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_6, [1, 116, 28, 28]), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_7, %arg76_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 116), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_7, %arg86_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf35,%buf39
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1455104, 'x': 363776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_13(in_ptr0, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 116
    xnumel = 784
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 784*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 116*x1), tmp0, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 116*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/cd/ccd24zkf5jfan7oyzfcig63xtztskudpkgf42m2em4gg4k6ghm27.py
# Topologically Sorted Source Nodes: [input_46], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_46 => add_30, add_31, mul_30, mul_31, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg77_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %arg78_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %arg80_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %unsqueeze_120 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg77_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %add_30 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg78_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_30 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_31 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg80_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_31 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %unsqueeze_127), kwargs = {})
#   return %add_31
triton_poi_fused__native_batch_norm_legit_no_training_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 274688}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 22736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 116)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/2s/c2s26j2ynhtlhk7vwiez3fiwlsxxokev54bgfcx42z6w5m6wh6ar.py
# Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_51 => add_34, add_35, mul_34, mul_35, rsqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   input_52 => relu_11
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 116, 28, 28][90944, 1, 3248, 116]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg87_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg87_1]
#   %arg88_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %arg89_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %arg90_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %unsqueeze_136 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg87_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %unsqueeze_137), kwargs = {})
#   %add_34 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg88_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg89_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_35 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_34, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_35 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_143), kwargs = {})
#   %relu_11 : Tensor "f32[1, 116, 28, 28][90944, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_35,), kwargs = {})
#   return %relu_11
triton_poi_fused__native_batch_norm_legit_no_training_relu_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1093184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 90944
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 116)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/sp/csplxoq5prztdqcp24vbt4qgi3gdwixnojeswumzrnab5cd64txi.py
# Topologically Sorted Source Nodes: [input_48, input_49, input_56, input_57, stack_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
# Source node to ATen node mapping:
#   input_48 => add_32, add_33, mul_32, mul_33, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_49 => relu_10
#   input_56 => add_38, add_39, mul_38, mul_39, rsqrt_19, sub_19, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   input_57 => relu_12
#   stack_4 => cat_4
# Graph fragment:
#   %convolution_16 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_16]
#   %arg82_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg82_1]
#   %arg83_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg83_1]
#   %arg84_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg84_1]
#   %arg85_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg85_1]
#   %convolution_19 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_19]
#   %arg97_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %unsqueeze_128 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg82_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_32 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg83_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_32,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_33 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_33 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_135), kwargs = {})
#   %relu_10 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_33,), kwargs = {})
#   %unsqueeze_152 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_19 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_19, %unsqueeze_153), kwargs = {})
#   %add_38 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_38,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_38 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg99_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_39 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_39 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_159), kwargs = {})
#   %relu_12 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_39,), kwargs = {})
#   %cat_4 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_10, %relu_12], 2), kwargs = {})
#   return %cat_4
triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_16 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 549376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 1624
    x3 = (xindex % 1624)
    x0 = (xindex % 116)
    x4 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 14, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x3 + 1624*(x2)), tmp6 & xmask, other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 - tmp8
    tmp10 = tl.load(in_ptr2 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 1e-05, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp9 * tmp13
    tmp15 = tl.load(in_ptr3 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.load(in_ptr4 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.full([1], 0, tl.int32)
    tmp20 = tl.maximum(tmp19, tmp18, tl.PropagateNan.ALL)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 28, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr5 + (x3 + 1624*((-14) + x2)), tmp23 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr6 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tl.load(in_ptr7 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 1e-05, tl.float32)
    tmp31 = tmp29 + tmp30
    tmp32 = libdevice.rsqrt(tmp31)
    tmp33 = tmp28 * tmp32
    tmp34 = tl.load(in_ptr8 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.load(in_ptr9 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp35 + tmp36
    tmp38 = tl.full([1], 0, tl.int32)
    tmp39 = tl.maximum(tmp38, tmp37, tl.PropagateNan.ALL)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tl.store(out_ptr0 + (x4), tmp42, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/3p/c3p5572fljpwu7qlrs2zh7qm7dgqdvd3odqpwvabv4i73mw3mbax.py
# Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_59], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_3 => split_3
#   input_58 => view_9
#   input_59 => convolution_20
#   stack_4 => view_8
# Graph fragment:
#   %cat_4 : Tensor "f32[1, 116, 28, 14][45472, 1, 1624, 116]cuda:0" = PlaceHolder[target=cat_4]
#   %view_8 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_9 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [1, 232, 14, 14]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 116, 1), kwargs = {})
#   %convolution_20 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_9, %arg101_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf46
triton_poi_fused_convolution_split_stack_view_17 = async_compile.triton('triton_poi_fused_convolution_split_stack_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_split_stack_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 181888, 'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_split_stack_view_17(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 116
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (58 + 116*x1 + 22736*((y0 % 2)) + (y0 // 2)), xmask & ymask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (y0 + 116*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/ft/cft36iiwhf3n35tf3fx43yt7cwgfokwpzuxapyntcpdk5chtnvpg.py
# Topologically Sorted Source Nodes: [input_60, input_61], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_60 => add_40, add_41, mul_40, mul_41, rsqrt_20, sub_20, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   input_61 => relu_13
# Graph fragment:
#   %convolution_20 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_20]
#   %arg102_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %arg103_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %unsqueeze_160 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg102_1, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %sub_20 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_20, %unsqueeze_161), kwargs = {})
#   %add_40 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg103_1, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_20, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_40 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg104_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %unsqueeze_165), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %add_41 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_167), kwargs = {})
#   %relu_13 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_41,), kwargs = {})
#   return %relu_13
triton_poi_fused__native_batch_norm_legit_no_training_relu_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 274688}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 22736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 116)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/ve/cveeizafz2d72275befrjanlsy2ctyp2v7nu5esg6txvquecupqm.py
# Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk_3 => split_3
#   input_58 => view_9
#   input_65 => add_44, add_45, mul_44, mul_45, rsqrt_22, sub_22, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   input_66 => relu_14
#   stack_4 => view_8
#   stack_5 => cat_5
# Graph fragment:
#   %cat_4 : Tensor "f32[1, 116, 28, 14][45472, 1, 1624, 116]cuda:0" = PlaceHolder[target=cat_4]
#   %convolution_22 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_22]
#   %arg112_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %view_8 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_9 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [1, 232, 14, 14]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 116, 1), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_22 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_177), kwargs = {})
#   %add_44 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_22, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_183), kwargs = {})
#   %relu_14 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_8, %relu_14], 2), kwargs = {})
#   return %cat_5
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90944, 'x': 365632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 116
    xnumel = 392
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 14
    x1 = (xindex % 14)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 14, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (116*x1 + 1624*(x2) + 22736*((y0 % 2)) + (y0 // 2)), tmp6 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 28, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 116*x1 + 1624*((-14) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 392*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/4v/c4vonyjnqp7kiggjatmwcvmroylis3ovp5duxwgq4fxj2ekzyafj.py
# Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_68], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk_3 => split_3
#   chunk_4 => split_4
#   input_58 => view_9
#   input_65 => add_44, add_45, mul_44, mul_45, rsqrt_22, sub_22, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   input_66 => relu_14
#   input_67 => view_11
#   input_68 => convolution_23
#   stack_4 => view_8
#   stack_5 => cat_5, view_10
# Graph fragment:
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %view_8 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_9 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [1, 232, 14, 14]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 116, 1), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_22 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_177), kwargs = {})
#   %add_44 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_22, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_183), kwargs = {})
#   %relu_14 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_8, %relu_14], 2), kwargs = {})
#   %view_10 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_11 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_10, [1, 232, 14, 14]), kwargs = {})
#   %split_4 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_11, 116, 1), kwargs = {})
#   %convolution_23 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_11, %arg116_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf53
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 181888, 'x': 90944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 116
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (22736 + x1 + 196*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 116*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/h4/ch4kcqgko4ataax3qzxtvnstyl2bgfoep3noqrs36bq3e4igqasl.py
# Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk_3 => split_3
#   chunk_4 => split_4
#   input_58 => view_9
#   input_65 => add_44, add_45, mul_44, mul_45, rsqrt_22, sub_22, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   input_66 => relu_14
#   input_67 => view_11
#   input_74 => add_50, add_51, mul_50, mul_51, rsqrt_25, sub_25, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   input_75 => relu_16
#   stack_4 => view_8
#   stack_5 => cat_5, view_10
#   stack_6 => cat_6
# Graph fragment:
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0" = PlaceHolder[target=cat_5]
#   %convolution_25 : Tensor "f32[1, 116, 14, 14][22736, 1, 1624, 116]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg127_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %arg128_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %arg129_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg129_1]
#   %arg130_1 : Tensor "f32[116][1]cuda:0" = PlaceHolder[target=arg130_1]
#   %view_8 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_9 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [1, 232, 14, 14]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 116, 1), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_22 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_177), kwargs = {})
#   %add_44 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_22, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_183), kwargs = {})
#   %relu_14 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_8, %relu_14], 2), kwargs = {})
#   %view_10 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_11 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_10, [1, 232, 14, 14]), kwargs = {})
#   %split_4 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_11, 116, 1), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg127_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_50 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg128_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg129_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_51 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_207), kwargs = {})
#   %relu_16 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_51,), kwargs = {})
#   %cat_6 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_10, %relu_16], 2), kwargs = {})
#   return %cat_6
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90944, 'x': 547520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 116
    xnumel = 392
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 14
    x1 = (xindex % 14)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 14, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x1 + 14*(x2) + 196*y0), tmp6 & xmask & ymask, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 28, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 116*x1 + 1624*((-14) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 392*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/7h/c7haxt77yg3ufm3hgjnpzknemg2fkqlvkjppdhxhlcfo56wt3acg.py
# Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_119, input_120, stack_11, input_121, input_122, input_127], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk_3 => split_3
#   chunk_4 => split_4
#   chunk_5 => split_5
#   chunk_6 => split_6
#   chunk_7 => split_7
#   chunk_8 => split_8
#   chunk_9 => split_9
#   input_101 => add_68, add_69, mul_68, mul_69, rsqrt_34, sub_34, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279
#   input_102 => relu_22
#   input_103 => view_19
#   input_110 => add_74, add_75, mul_74, mul_75, rsqrt_37, sub_37, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303
#   input_111 => relu_24
#   input_112 => view_21
#   input_119 => add_80, add_81, mul_80, mul_81, rsqrt_40, sub_40, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323, unsqueeze_324, unsqueeze_325, unsqueeze_326, unsqueeze_327
#   input_120 => relu_26
#   input_121 => view_23
#   input_122 => convolution_41
#   input_127 => convolution_43
#   input_58 => view_9
#   input_65 => add_44, add_45, mul_44, mul_45, rsqrt_22, sub_22, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   input_66 => relu_14
#   input_67 => view_11
#   input_74 => add_50, add_51, mul_50, mul_51, rsqrt_25, sub_25, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   input_75 => relu_16
#   input_76 => view_13
#   input_83 => add_56, add_57, mul_56, mul_57, rsqrt_28, sub_28, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
#   input_84 => relu_18
#   input_85 => view_15
#   input_92 => add_62, add_63, mul_62, mul_63, rsqrt_31, sub_31, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253, unsqueeze_254, unsqueeze_255
#   input_93 => relu_20
#   input_94 => view_17
#   stack_10 => cat_10, view_20
#   stack_11 => cat_11, view_22
#   stack_4 => view_8
#   stack_5 => cat_5, view_10
#   stack_6 => cat_6, view_12
#   stack_7 => cat_7, view_14
#   stack_8 => cat_8, view_16
#   stack_9 => cat_9, view_18
# Graph fragment:
#   %cat_11 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0" = PlaceHolder[target=cat_11]
#   %view_8 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_9 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [1, 232, 14, 14]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_9, 116, 1), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_22 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_177), kwargs = {})
#   %add_44 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_22, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_183), kwargs = {})
#   %relu_14 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   %cat_5 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_8, %relu_14], 2), kwargs = {})
#   %view_10 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_11 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_10, [1, 232, 14, 14]), kwargs = {})
#   %split_4 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_11, 116, 1), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg127_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_50 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg128_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg129_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_51 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_207), kwargs = {})
#   %relu_16 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_51,), kwargs = {})
#   %cat_6 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_10, %relu_16], 2), kwargs = {})
#   %view_12 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_6, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_13 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_12, [1, 232, 14, 14]), kwargs = {})
#   %split_5 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_13, 116, 1), kwargs = {})
#   %unsqueeze_224 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg142_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %sub_28 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_225), kwargs = {})
#   %add_56 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg143_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %mul_56 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_227), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg144_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_57 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_56, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg145_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_57 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %unsqueeze_231), kwargs = {})
#   %relu_18 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_57,), kwargs = {})
#   %cat_7 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_12, %relu_18], 2), kwargs = {})
#   %view_14 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_7, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_15 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_14, [1, 232, 14, 14]), kwargs = {})
#   %split_6 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_15, 116, 1), kwargs = {})
#   %unsqueeze_248 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg157_1, -1), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, -1), kwargs = {})
#   %sub_31 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_31, %unsqueeze_249), kwargs = {})
#   %add_62 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg158_1, 1e-05), kwargs = {})
#   %rsqrt_31 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_31, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %unsqueeze_251), kwargs = {})
#   %unsqueeze_252 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg159_1, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %mul_63 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %unsqueeze_253), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg160_1, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %unsqueeze_255), kwargs = {})
#   %relu_20 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_63,), kwargs = {})
#   %cat_8 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_14, %relu_20], 2), kwargs = {})
#   %view_16 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_8, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_17 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_16, [1, 232, 14, 14]), kwargs = {})
#   %split_7 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_17, 116, 1), kwargs = {})
#   %unsqueeze_272 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg172_1, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %sub_34 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_273), kwargs = {})
#   %add_68 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg173_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %mul_68 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %unsqueeze_275), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg174_1, -1), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, -1), kwargs = {})
#   %mul_69 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %unsqueeze_277), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg175_1, -1), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, -1), kwargs = {})
#   %add_69 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %unsqueeze_279), kwargs = {})
#   %relu_22 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_69,), kwargs = {})
#   %cat_9 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_16, %relu_22], 2), kwargs = {})
#   %view_18 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_9, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_19 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_18, [1, 232, 14, 14]), kwargs = {})
#   %split_8 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_19, 116, 1), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %unsqueeze_297), kwargs = {})
#   %add_74 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg188_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_74,), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, -1), kwargs = {})
#   %mul_74 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_299), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg189_1, -1), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, -1), kwargs = {})
#   %mul_75 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %unsqueeze_301), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg190_1, -1), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, -1), kwargs = {})
#   %add_75 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %unsqueeze_303), kwargs = {})
#   %relu_24 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_75,), kwargs = {})
#   %cat_10 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_18, %relu_24], 2), kwargs = {})
#   %view_20 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_10, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_21 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_20, [1, 232, 14, 14]), kwargs = {})
#   %split_9 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_21, 116, 1), kwargs = {})
#   %unsqueeze_320 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg202_1, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_321), kwargs = {})
#   %add_80 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg203_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[116][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_323), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg204_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_325), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[116, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg205_1, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[116, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %add_81 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_327), kwargs = {})
#   %relu_26 : Tensor "f32[1, 116, 14, 14][22736, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_81,), kwargs = {})
#   %cat_11 : Tensor "f32[1, 116, 28, 14][45472, 392, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_20, %relu_26], 2), kwargs = {})
#   %view_22 : Tensor "f32[1, 116, 2, 14, 14][45472, 392, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_11, [1, 116, 2, 14, 14]), kwargs = {})
#   %view_23 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_22, [1, 232, 14, 14]), kwargs = {})
#   %convolution_41 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_23, %arg206_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 232), kwargs = {})
#   %convolution_43 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_23, %arg216_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf95,%buf99
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 727552, 'x': 181888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_22(in_ptr0, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 232
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 196*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 232*x1), tmp0, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 232*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/54/c54hcanf5alvyzlslttekrmgzdbk4l3wb5vgtwyaycinpqkwkslo.py
# Topologically Sorted Source Nodes: [input_123], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_123 => add_82, add_83, mul_82, mul_83, rsqrt_41, sub_41, unsqueeze_328, unsqueeze_329, unsqueeze_330, unsqueeze_331, unsqueeze_332, unsqueeze_333, unsqueeze_334, unsqueeze_335
# Graph fragment:
#   %convolution_41 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_41]
#   %arg207_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg207_1]
#   %arg208_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg208_1]
#   %arg209_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg209_1]
#   %arg210_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg210_1]
#   %unsqueeze_328 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, -1), kwargs = {})
#   %unsqueeze_329 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_328, -1), kwargs = {})
#   %sub_41 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_41, %unsqueeze_329), kwargs = {})
#   %add_82 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg208_1, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %unsqueeze_330 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_41, -1), kwargs = {})
#   %unsqueeze_331 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_330, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %unsqueeze_331), kwargs = {})
#   %unsqueeze_332 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg209_1, -1), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_332, -1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_333), kwargs = {})
#   %unsqueeze_334 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg210_1, -1), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, -1), kwargs = {})
#   %add_83 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_335), kwargs = {})
#   return %add_83
triton_poi_fused__native_batch_norm_legit_no_training_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 140128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 232)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/vn/cvn4q4cresoxe4ewwrkb3mgtdyosneqx2gmfayp4i7kbsqpaayby.py
# Topologically Sorted Source Nodes: [input_128, input_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_128 => add_86, add_87, mul_86, mul_87, rsqrt_43, sub_43, unsqueeze_344, unsqueeze_345, unsqueeze_346, unsqueeze_347, unsqueeze_348, unsqueeze_349, unsqueeze_350, unsqueeze_351
#   input_129 => relu_28
# Graph fragment:
#   %convolution_43 : Tensor "f32[1, 232, 14, 14][45472, 1, 3248, 232]cuda:0" = PlaceHolder[target=convolution_43]
#   %arg217_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %arg220_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg220_1]
#   %unsqueeze_344 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_344, -1), kwargs = {})
#   %sub_43 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %unsqueeze_345), kwargs = {})
#   %add_86 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg218_1, 1e-05), kwargs = {})
#   %rsqrt_43 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_86,), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_43, -1), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, -1), kwargs = {})
#   %mul_86 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %unsqueeze_347), kwargs = {})
#   %unsqueeze_348 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_348, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %unsqueeze_349), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_351 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_350, -1), kwargs = {})
#   %add_87 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_351), kwargs = {})
#   %relu_28 : Tensor "f32[1, 232, 14, 14][45472, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_87,), kwargs = {})
#   return %relu_28
triton_poi_fused__native_batch_norm_legit_no_training_relu_24 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 549376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 45472
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 232)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/lc/clcooqkvpjlvkl3cqvfnkqleuiztyh5zhhhrip2inufhkxjrn2f7.py
# Topologically Sorted Source Nodes: [input_125, input_126, input_133, input_134, stack_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
# Source node to ATen node mapping:
#   input_125 => add_84, add_85, mul_84, mul_85, rsqrt_42, sub_42, unsqueeze_336, unsqueeze_337, unsqueeze_338, unsqueeze_339, unsqueeze_340, unsqueeze_341, unsqueeze_342, unsqueeze_343
#   input_126 => relu_27
#   input_133 => add_90, add_91, mul_90, mul_91, rsqrt_45, sub_45, unsqueeze_360, unsqueeze_361, unsqueeze_362, unsqueeze_363, unsqueeze_364, unsqueeze_365, unsqueeze_366, unsqueeze_367
#   input_134 => relu_29
#   stack_12 => cat_12
# Graph fragment:
#   %convolution_42 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_42]
#   %arg212_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %arg213_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %arg214_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg214_1]
#   %arg215_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg215_1]
#   %convolution_45 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_45]
#   %arg227_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg227_1]
#   %arg228_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg228_1]
#   %arg229_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %arg230_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg230_1]
#   %unsqueeze_336 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, -1), kwargs = {})
#   %unsqueeze_337 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_336, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_42, %unsqueeze_337), kwargs = {})
#   %add_84 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg213_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_84,), kwargs = {})
#   %unsqueeze_338 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_339 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_338, -1), kwargs = {})
#   %mul_84 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_339), kwargs = {})
#   %unsqueeze_340 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg214_1, -1), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_340, -1), kwargs = {})
#   %mul_85 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %unsqueeze_341), kwargs = {})
#   %unsqueeze_342 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg215_1, -1), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_342, -1), kwargs = {})
#   %add_85 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %unsqueeze_343), kwargs = {})
#   %relu_27 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_85,), kwargs = {})
#   %unsqueeze_360 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg227_1, -1), kwargs = {})
#   %unsqueeze_361 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_360, -1), kwargs = {})
#   %sub_45 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_45, %unsqueeze_361), kwargs = {})
#   %add_90 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg228_1, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_90,), kwargs = {})
#   %unsqueeze_362 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_45, -1), kwargs = {})
#   %unsqueeze_363 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_362, -1), kwargs = {})
#   %mul_90 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %unsqueeze_363), kwargs = {})
#   %unsqueeze_364 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg229_1, -1), kwargs = {})
#   %unsqueeze_365 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_364, -1), kwargs = {})
#   %mul_91 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_90, %unsqueeze_365), kwargs = {})
#   %unsqueeze_366 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg230_1, -1), kwargs = {})
#   %unsqueeze_367 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_366, -1), kwargs = {})
#   %add_91 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_91, %unsqueeze_367), kwargs = {})
#   %relu_29 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_91,), kwargs = {})
#   %cat_12 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%relu_27, %relu_29], 2), kwargs = {})
#   return %cat_12
triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_25 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 280256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 22736
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex // 1624
    x3 = (xindex % 1624)
    x0 = (xindex % 232)
    x4 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 7, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x3 + 1624*(x2)), tmp6 & xmask, other=0.0)
    tmp8 = tl.load(in_ptr1 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 - tmp8
    tmp10 = tl.load(in_ptr2 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.full([1], 1e-05, tl.float32)
    tmp12 = tmp10 + tmp11
    tmp13 = libdevice.rsqrt(tmp12)
    tmp14 = tmp9 * tmp13
    tmp15 = tl.load(in_ptr3 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tmp14 * tmp15
    tmp17 = tl.load(in_ptr4 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp16 + tmp17
    tmp19 = tl.full([1], 0, tl.int32)
    tmp20 = tl.maximum(tmp19, tmp18, tl.PropagateNan.ALL)
    tmp21 = tl.full(tmp20.shape, 0.0, tmp20.dtype)
    tmp22 = tl.where(tmp6, tmp20, tmp21)
    tmp23 = tmp0 >= tmp5
    tmp24 = tl.full([1], 14, tl.int64)
    tmp25 = tmp0 < tmp24
    tmp26 = tl.load(in_ptr5 + (x3 + 1624*((-7) + x2)), tmp23 & xmask, other=0.0)
    tmp27 = tl.load(in_ptr6 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp28 = tmp26 - tmp27
    tmp29 = tl.load(in_ptr7 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp30 = tl.full([1], 1e-05, tl.float32)
    tmp31 = tmp29 + tmp30
    tmp32 = libdevice.rsqrt(tmp31)
    tmp33 = tmp28 * tmp32
    tmp34 = tl.load(in_ptr8 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp35 = tmp33 * tmp34
    tmp36 = tl.load(in_ptr9 + (x0), tmp23 & xmask, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp35 + tmp36
    tmp38 = tl.full([1], 0, tl.int32)
    tmp39 = tl.maximum(tmp38, tmp37, tl.PropagateNan.ALL)
    tmp40 = tl.full(tmp39.shape, 0.0, tmp39.dtype)
    tmp41 = tl.where(tmp23, tmp39, tmp40)
    tmp42 = tl.where(tmp6, tmp22, tmp41)
    tl.store(out_ptr0 + (x4), tmp42, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/3u/c3uxzwzbo5np2zokaqk2z45rhop2efw6nr2vtmrmqxpmxnjvcmj2.py
# Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_136], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_10 => split_10
#   input_135 => view_25
#   input_136 => convolution_46
#   stack_12 => view_24
# Graph fragment:
#   %cat_12 : Tensor "f32[1, 232, 14, 7][22736, 1, 1624, 232]cuda:0" = PlaceHolder[target=cat_12]
#   %view_24 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_25 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 464, 7, 7]), kwargs = {})
#   %split_10 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_25, 232, 1), kwargs = {})
#   %convolution_46 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_23, %arg231_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf106
triton_poi_fused_convolution_split_stack_view_26 = async_compile.triton('triton_poi_fused_convolution_split_stack_view_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_split_stack_view_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90944, 'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_split_stack_view_26(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 232
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (116 + 232*x1 + 11368*((y0 % 2)) + (y0 // 2)), xmask & ymask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (y0 + 232*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/ol/colqcoa7pmiti2ho4ru4wc2bfxourlbrafpznzoabd6dbvcmtyes.py
# Topologically Sorted Source Nodes: [input_137, input_138], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_137 => add_92, add_93, mul_92, mul_93, rsqrt_46, sub_46, unsqueeze_368, unsqueeze_369, unsqueeze_370, unsqueeze_371, unsqueeze_372, unsqueeze_373, unsqueeze_374, unsqueeze_375
#   input_138 => relu_30
# Graph fragment:
#   %convolution_46 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_46]
#   %arg232_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %arg233_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg233_1]
#   %arg234_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg234_1]
#   %arg235_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg235_1]
#   %unsqueeze_368 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg232_1, -1), kwargs = {})
#   %unsqueeze_369 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, -1), kwargs = {})
#   %sub_46 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_46, %unsqueeze_369), kwargs = {})
#   %add_92 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg233_1, 1e-05), kwargs = {})
#   %rsqrt_46 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_92,), kwargs = {})
#   %unsqueeze_370 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_46, -1), kwargs = {})
#   %unsqueeze_371 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, -1), kwargs = {})
#   %mul_92 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %unsqueeze_371), kwargs = {})
#   %unsqueeze_372 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg234_1, -1), kwargs = {})
#   %unsqueeze_373 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_372, -1), kwargs = {})
#   %mul_93 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_92, %unsqueeze_373), kwargs = {})
#   %unsqueeze_374 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg235_1, -1), kwargs = {})
#   %unsqueeze_375 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_374, -1), kwargs = {})
#   %add_93 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_375), kwargs = {})
#   %relu_30 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_93,), kwargs = {})
#   return %relu_30
triton_poi_fused__native_batch_norm_legit_no_training_relu_27 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 140128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11368
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 232)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/g2/cg2i4vutr2czafre575t4hr4c6gm5bmnqjd37q22dfyetgny7ypk.py
# Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk_10 => split_10
#   input_135 => view_25
#   input_142 => add_96, add_97, mul_96, mul_97, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_143 => relu_31
#   stack_12 => view_24
#   stack_13 => cat_13
# Graph fragment:
#   %cat_12 : Tensor "f32[1, 232, 14, 7][22736, 1, 1624, 232]cuda:0" = PlaceHolder[target=cat_12]
#   %convolution_48 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_48]
#   %arg242_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %arg243_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg243_1]
#   %arg244_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg244_1]
#   %arg245_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg245_1]
#   %view_24 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_25 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 464, 7, 7]), kwargs = {})
#   %split_10 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_25, 232, 1), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_385), kwargs = {})
#   %add_96 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg243_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_96 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg245_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %unsqueeze_391), kwargs = {})
#   %relu_31 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_97,), kwargs = {})
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_22, %relu_31], 2), kwargs = {})
#   return %cat_13
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_28 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 45472, 'x': 185600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 232
    xnumel = 98
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 7
    x1 = (xindex % 7)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 7, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (232*x1 + 1624*(x2) + 11368*((y0 % 2)) + (y0 // 2)), tmp6 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 14, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 232*x1 + 1624*((-7) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 98*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/cs/ccsifupw2q4oqpdbugw7dniaao4qj7pwz3lyidhzkokpf35sghss.py
# Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_145], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk_10 => split_10
#   chunk_11 => split_11
#   input_135 => view_25
#   input_142 => add_96, add_97, mul_96, mul_97, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_143 => relu_31
#   input_144 => view_27
#   input_145 => convolution_49
#   stack_12 => view_24
#   stack_13 => cat_13, view_26
# Graph fragment:
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %view_24 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_25 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 464, 7, 7]), kwargs = {})
#   %split_10 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_25, 232, 1), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_385), kwargs = {})
#   %add_96 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg243_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_96 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg245_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %unsqueeze_391), kwargs = {})
#   %relu_31 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_97,), kwargs = {})
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_22, %relu_31], 2), kwargs = {})
#   %view_26 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_27 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_26, [1, 464, 7, 7]), kwargs = {})
#   %split_11 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_27, 232, 1), kwargs = {})
#   %convolution_49 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_25, %arg246_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf113
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90944, 'x': 45472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 232
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (11368 + x1 + 49*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 232*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/wy/cwyhohcsnhob2b4wt6spodmibbtrcak5vv4nonweavf6dunq7frb.py
# Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   chunk_10 => split_10
#   chunk_11 => split_11
#   input_135 => view_25
#   input_142 => add_96, add_97, mul_96, mul_97, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_143 => relu_31
#   input_144 => view_27
#   input_151 => add_102, add_103, mul_102, mul_103, rsqrt_51, sub_51, unsqueeze_408, unsqueeze_409, unsqueeze_410, unsqueeze_411, unsqueeze_412, unsqueeze_413, unsqueeze_414, unsqueeze_415
#   input_152 => relu_33
#   stack_12 => view_24
#   stack_13 => cat_13, view_26
#   stack_14 => cat_14
# Graph fragment:
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0" = PlaceHolder[target=cat_13]
#   %convolution_51 : Tensor "f32[1, 232, 7, 7][11368, 1, 1624, 232]cuda:0" = PlaceHolder[target=convolution_51]
#   %arg257_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg257_1]
#   %arg258_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg258_1]
#   %arg259_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg259_1]
#   %arg260_1 : Tensor "f32[232][1]cuda:0" = PlaceHolder[target=arg260_1]
#   %view_24 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_25 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 464, 7, 7]), kwargs = {})
#   %split_10 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_25, 232, 1), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_385), kwargs = {})
#   %add_96 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg243_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_96 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg245_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %unsqueeze_391), kwargs = {})
#   %relu_31 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_97,), kwargs = {})
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_22, %relu_31], 2), kwargs = {})
#   %view_26 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_27 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_26, [1, 464, 7, 7]), kwargs = {})
#   %split_11 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_27, 232, 1), kwargs = {})
#   %unsqueeze_408 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg257_1, -1), kwargs = {})
#   %unsqueeze_409 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_408, -1), kwargs = {})
#   %sub_51 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_51, %unsqueeze_409), kwargs = {})
#   %add_102 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg258_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_102,), kwargs = {})
#   %unsqueeze_410 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_411 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, -1), kwargs = {})
#   %mul_102 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %unsqueeze_411), kwargs = {})
#   %unsqueeze_412 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg259_1, -1), kwargs = {})
#   %unsqueeze_413 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_412, -1), kwargs = {})
#   %mul_103 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_102, %unsqueeze_413), kwargs = {})
#   %unsqueeze_414 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg260_1, -1), kwargs = {})
#   %unsqueeze_415 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_414, -1), kwargs = {})
#   %add_103 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_103, %unsqueeze_415), kwargs = {})
#   %relu_33 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_103,), kwargs = {})
#   %cat_14 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_24, %relu_33], 2), kwargs = {})
#   return %cat_14
triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 45472, 'x': 276544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 232
    xnumel = 98
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex // 7
    x1 = (xindex % 7)
    y0 = yindex
    x3 = xindex
    tmp0 = (x2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 7, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x1 + 7*(x2) + 49*y0), tmp6 & xmask & ymask, other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 14, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (y0 + 232*x1 + 1624*((-7) + x2)), tmp8 & xmask & ymask, other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 - tmp12
    tmp14 = tl.load(in_ptr3 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp15 = tl.full([1, 1], 1e-05, tl.float32)
    tmp16 = tmp14 + tmp15
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp13 * tmp17
    tmp19 = tl.load(in_ptr4 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp20 = tmp18 * tmp19
    tmp21 = tl.load(in_ptr5 + (tl.broadcast_to(y0, [YBLOCK, XBLOCK])), tmp8 & xmask & ymask, eviction_policy='evict_last', other=0.0)
    tmp22 = tmp20 + tmp21
    tmp23 = tl.full([1, 1], 0, tl.int32)
    tmp24 = tl.maximum(tmp23, tmp22, tl.PropagateNan.ALL)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp8, tmp24, tmp25)
    tmp27 = tl.where(tmp6, tmp7, tmp26)
    tl.store(out_ptr0 + (x3 + 98*y0), tmp27, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/4m/c4mippip37bmb7ds7gpyqr7qship6mdx7wn3reclryfrr7m6lemi.py
# Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_160, input_161, stack_15, input_162, input_163], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   chunk_10 => split_10
#   chunk_11 => split_11
#   chunk_12 => split_12
#   input_135 => view_25
#   input_142 => add_96, add_97, mul_96, mul_97, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_143 => relu_31
#   input_144 => view_27
#   input_151 => add_102, add_103, mul_102, mul_103, rsqrt_51, sub_51, unsqueeze_408, unsqueeze_409, unsqueeze_410, unsqueeze_411, unsqueeze_412, unsqueeze_413, unsqueeze_414, unsqueeze_415
#   input_152 => relu_33
#   input_153 => view_29
#   input_160 => add_108, add_109, mul_108, mul_109, rsqrt_54, sub_54, unsqueeze_432, unsqueeze_433, unsqueeze_434, unsqueeze_435, unsqueeze_436, unsqueeze_437, unsqueeze_438, unsqueeze_439
#   input_161 => relu_35
#   input_162 => view_31
#   input_163 => convolution_55
#   stack_12 => view_24
#   stack_13 => cat_13, view_26
#   stack_14 => cat_14, view_28
#   stack_15 => cat_15, view_30
# Graph fragment:
#   %cat_15 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0" = PlaceHolder[target=cat_15]
#   %view_24 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_12, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_25 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_24, [1, 464, 7, 7]), kwargs = {})
#   %split_10 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_25, 232, 1), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_385), kwargs = {})
#   %add_96 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg243_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_96 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg245_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_97 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %unsqueeze_391), kwargs = {})
#   %relu_31 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_97,), kwargs = {})
#   %cat_13 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_22, %relu_31], 2), kwargs = {})
#   %view_26 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_13, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_27 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_26, [1, 464, 7, 7]), kwargs = {})
#   %split_11 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_27, 232, 1), kwargs = {})
#   %unsqueeze_408 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg257_1, -1), kwargs = {})
#   %unsqueeze_409 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_408, -1), kwargs = {})
#   %sub_51 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_51, %unsqueeze_409), kwargs = {})
#   %add_102 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg258_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_102,), kwargs = {})
#   %unsqueeze_410 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_411 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, -1), kwargs = {})
#   %mul_102 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %unsqueeze_411), kwargs = {})
#   %unsqueeze_412 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg259_1, -1), kwargs = {})
#   %unsqueeze_413 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_412, -1), kwargs = {})
#   %mul_103 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_102, %unsqueeze_413), kwargs = {})
#   %unsqueeze_414 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg260_1, -1), kwargs = {})
#   %unsqueeze_415 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_414, -1), kwargs = {})
#   %add_103 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_103, %unsqueeze_415), kwargs = {})
#   %relu_33 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_103,), kwargs = {})
#   %cat_14 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_24, %relu_33], 2), kwargs = {})
#   %view_28 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_14, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_29 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_28, [1, 464, 7, 7]), kwargs = {})
#   %split_12 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%view_29, 232, 1), kwargs = {})
#   %unsqueeze_432 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg272_1, -1), kwargs = {})
#   %unsqueeze_433 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_432, -1), kwargs = {})
#   %sub_54 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_54, %unsqueeze_433), kwargs = {})
#   %add_108 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg273_1, 1e-05), kwargs = {})
#   %rsqrt_54 : Tensor "f32[232][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_108,), kwargs = {})
#   %unsqueeze_434 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_54, -1), kwargs = {})
#   %unsqueeze_435 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_434, -1), kwargs = {})
#   %mul_108 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_54, %unsqueeze_435), kwargs = {})
#   %unsqueeze_436 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg274_1, -1), kwargs = {})
#   %unsqueeze_437 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_436, -1), kwargs = {})
#   %mul_109 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_108, %unsqueeze_437), kwargs = {})
#   %unsqueeze_438 : Tensor "f32[232, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg275_1, -1), kwargs = {})
#   %unsqueeze_439 : Tensor "f32[232, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_438, -1), kwargs = {})
#   %add_109 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_109, %unsqueeze_439), kwargs = {})
#   %relu_35 : Tensor "f32[1, 232, 7, 7][11368, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_109,), kwargs = {})
#   %cat_15 : Tensor "f32[1, 232, 14, 7][22736, 98, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%getitem_26, %relu_35], 2), kwargs = {})
#   %view_30 : Tensor "f32[1, 232, 2, 7, 7][22736, 98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_15, [1, 232, 2, 7, 7]), kwargs = {})
#   %view_31 : Tensor "f32[1, 464, 7, 7][22736, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_30, [1, 464, 7, 7]), kwargs = {})
#   %convolution_55 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_31, %arg276_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf127
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_31 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_31', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 181888, 'x': 90944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_31(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 464
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 49*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 464*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /artifact/work/vision-follow/cache/ye/cyeddl6ghuu5allmiztgua5lhyfqmsjjpqkn4on3pgrmottokrbf.py
# Topologically Sorted Source Nodes: [input_164, input_165, x_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_164 => add_110, add_111, mul_110, mul_111, rsqrt_55, sub_55, unsqueeze_440, unsqueeze_441, unsqueeze_442, unsqueeze_443, unsqueeze_444, unsqueeze_445, unsqueeze_446, unsqueeze_447
#   input_165 => relu_36
#   x_1 => mean
# Graph fragment:
#   %convolution_55 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=convolution_55]
#   %arg277_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg277_1]
#   %arg278_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg278_1]
#   %arg279_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg279_1]
#   %arg280_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg280_1]
#   %buf129 : Tensor "f32[1, 1024][1024, 1]cuda:0" = PlaceHolder[target=buf129]
#   %unsqueeze_440 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg277_1, -1), kwargs = {})
#   %unsqueeze_441 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_440, -1), kwargs = {})
#   %sub_55 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_55, %unsqueeze_441), kwargs = {})
#   %add_110 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg278_1, 1e-05), kwargs = {})
#   %rsqrt_55 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_110,), kwargs = {})
#   %unsqueeze_442 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_55, -1), kwargs = {})
#   %unsqueeze_443 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_442, -1), kwargs = {})
#   %mul_110 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_55, %unsqueeze_443), kwargs = {})
#   %unsqueeze_444 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg279_1, -1), kwargs = {})
#   %unsqueeze_445 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_444, -1), kwargs = {})
#   %mul_111 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_110, %unsqueeze_445), kwargs = {})
#   %unsqueeze_446 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg280_1, -1), kwargs = {})
#   %unsqueeze_447 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_446, -1), kwargs = {})
#   %add_111 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_111, %unsqueeze_447), kwargs = {})
#   %relu_36 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_111,), kwargs = {})
#   %mean : Tensor "f32[1, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_36, [2, 3]), kwargs = {})
#   return %buf129,%mean
triton_per_fused__native_batch_norm_legit_no_training_mean_relu_32 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_relu_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_relu_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 225280, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_relu_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_ptr0 + (x0 + 1024*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1, 1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tl.full([1, 1], 49.0, tl.float32)
    tmp19 = (tmp17 / tmp18)
    tl.store(in_out_ptr0 + (x0), tmp19, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1 = args
        args.clear()
        assert_size_stride(arg1_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg1_1, buf0, 3, 50176, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg0_1, (24, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((24, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 72, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 24, 112, 112), (301056, 1, 2688, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_2.run(buf3, arg2_1, arg3_1, arg4_1, arg5_1, 301056, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            buf4 = empty_strided_cuda((1, 24, 56, 56), (75264, 1, 1344, 24), torch.float32)
            # Topologically Sorted Source Nodes: [input_2, input_3, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.max_pool2d_with_indices]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_max_pool2d_with_indices_relu_3.run(buf3, buf4, 75264, stream=raw_stream0)
            del buf3
            assert_size_stride(arg6_1, (24, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf5 = extern_kernels.convolution(buf4, arg6_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=24, bias=None)
            assert_tensor_metadata(buf5, (1, 24, 28, 28), (18816, 1, 672, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_4.run(buf6, arg7_1, arg8_1, arg9_1, arg10_1, 18816, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            assert_size_stride(arg11_1, (58, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_5, input_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf7 = extern_kernels.convolution(buf6, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf7, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf6
            assert_size_stride(arg16_1, (58, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten.convolution]
            buf8 = extern_kernels.convolution(buf4, arg16_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf8, (1, 58, 56, 56), (181888, 1, 3248, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg16_1
            del buf4
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf9 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_5.run(buf9, arg17_1, arg18_1, arg19_1, arg20_1, 181888, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            assert_size_stride(arg21_1, (58, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_10, input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf10 = extern_kernels.convolution(buf9, arg21_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=58, bias=None)
            assert_tensor_metadata(buf10, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf9
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1, arg25_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [input_13], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_6.run(buf11, arg22_1, arg23_1, arg24_1, arg25_1, 45472, stream=raw_stream0)
            del arg22_1
            del arg23_1
            del arg24_1
            del arg25_1
            assert_size_stride(arg26_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_13, input_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg26_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg26_1
            del buf11
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1, arg27_1, arg28_1, arg29_1, arg30_1), ((58, ), (58, ), (58, ), (58, ), (58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf13 = empty_strided_cuda((1, 58, 56, 28), (90944, 1, 1624, 58), torch.float32)
            # Topologically Sorted Source Nodes: [input_7, input_8, input_15, input_16, stack], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_7.run(buf7, arg12_1, arg13_1, arg14_1, arg15_1, buf12, arg27_1, arg28_1, arg29_1, arg30_1, buf13, 90944, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            del buf12
            buf14 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_18], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_split_stack_view_8.run(buf13, buf14, 58, 784, stream=raw_stream0)
            assert_size_stride(arg31_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_18], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            buf15 = extern_kernels.convolution(buf14, arg31_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf15, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            del buf14
            assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf16 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_9.run(buf16, arg32_1, arg33_1, arg34_1, arg35_1, 45472, stream=raw_stream0)
            del arg32_1
            del arg33_1
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (58, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf17 = extern_kernels.convolution(buf16, arg36_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=58, bias=None)
            assert_tensor_metadata(buf17, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            del buf16
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [input_22], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_6.run(buf18, arg37_1, arg38_1, arg39_1, arg40_1, 45472, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            del arg40_1
            assert_size_stride(arg41_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg41_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf19, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            del buf18
            assert_size_stride_grouped((arg42_1, arg43_1, arg44_1, arg45_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = empty_strided_cuda((1, 58, 56, 28), (90944, 1568, 28, 1), torch.float32)
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_10.run(buf13, buf19, arg42_1, arg43_1, arg44_1, arg45_1, buf20, 58, 1568, stream=raw_stream0)
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            buf21 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_27], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11.run(buf20, buf21, 58, 784, stream=raw_stream0)
            assert_size_stride(arg46_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_27], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf22 = extern_kernels.convolution(buf21, arg46_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf22, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            del buf21
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1, arg50_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf23 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [input_28, input_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_9.run(buf23, arg47_1, arg48_1, arg49_1, arg50_1, 45472, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            assert_size_stride(arg51_1, (58, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_28, input_29, input_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf24 = extern_kernels.convolution(buf23, arg51_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=58, bias=None)
            assert_tensor_metadata(buf24, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            del buf23
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf25 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_31], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_6.run(buf25, arg52_1, arg53_1, arg54_1, arg55_1, 45472, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride(arg56_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_31, input_32], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf26 = extern_kernels.convolution(buf25, arg56_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf26, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg56_1
            del buf25
            assert_size_stride_grouped((arg57_1, arg58_1, arg59_1, arg60_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = reinterpret_tensor(buf13, (1, 58, 56, 28), (90944, 1568, 28, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12.run(buf20, buf26, arg57_1, arg58_1, arg59_1, arg60_1, buf27, 58, 1568, stream=raw_stream0)
            del arg57_1
            del arg58_1
            del arg59_1
            del arg60_1
            buf28 = buf26; del buf26  # reuse
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_36], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_11.run(buf27, buf28, 58, 784, stream=raw_stream0)
            assert_size_stride(arg61_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_36], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg61_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg61_1
            del buf28
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1, arg65_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [input_37, input_38], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_9.run(buf30, arg62_1, arg63_1, arg64_1, arg65_1, 45472, stream=raw_stream0)
            del arg62_1
            del arg63_1
            del arg64_1
            del arg65_1
            assert_size_stride(arg66_1, (58, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_37, input_38, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg66_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=58, bias=None)
            assert_tensor_metadata(buf31, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg66_1
            assert_size_stride_grouped((arg67_1, arg68_1, arg69_1, arg70_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf32 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_40], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_6.run(buf32, arg67_1, arg68_1, arg69_1, arg70_1, 45472, stream=raw_stream0)
            del arg67_1
            del arg68_1
            del arg69_1
            del arg70_1
            assert_size_stride(arg71_1, (58, 58, 1, 1), (58, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_40, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf33 = extern_kernels.convolution(buf32, arg71_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf33, (1, 58, 28, 28), (45472, 1, 1624, 58), torch.float32, 'torch.ops.aten.convolution.default')
            del arg71_1
            assert_size_stride_grouped((arg72_1, arg73_1, arg74_1, arg75_1), ((58, ), (58, ), (58, ), (58, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf34 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_42, input_43, stack_3], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_12.run(buf27, buf33, arg72_1, arg73_1, arg74_1, arg75_1, buf34, 58, 1568, stream=raw_stream0)
            del arg72_1
            del arg73_1
            del arg74_1
            del arg75_1
            buf35 = reinterpret_tensor(buf27, (1, 116, 28, 28), (90944, 1, 3248, 116), 0); del buf27  # reuse
            buf39 = empty_strided_cuda((1, 116, 28, 28), (90944, 1, 3248, 116), torch.float32)
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_42, input_43, stack_3, input_44, input_45, input_50], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_13.run(buf34, buf35, buf39, 116, 784, stream=raw_stream0)
            del buf34
            assert_size_stride(arg76_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_42, input_43, stack_3, input_44, input_45], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf36 = extern_kernels.convolution(buf35, arg76_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf36, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            del buf35
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1, arg80_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf37 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [input_46], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf37, arg77_1, arg78_1, arg79_1, arg80_1, 22736, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            del arg80_1
            assert_size_stride(arg81_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_46, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf38 = extern_kernels.convolution(buf37, arg81_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf38, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg81_1
            del buf37
            assert_size_stride(arg86_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack, input_17, chunk, input_24, input_25, stack_1, input_26, chunk_1, input_33, input_34, stack_2, input_35, chunk_2, input_42, input_43, stack_3, input_44, input_50], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf40 = extern_kernels.convolution(buf39, arg86_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf40, (1, 116, 28, 28), (90944, 1, 3248, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            del buf39
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1, arg90_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf41 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_15.run(buf41, arg87_1, arg88_1, arg89_1, arg90_1, 90944, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            del arg90_1
            assert_size_stride(arg91_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf42 = extern_kernels.convolution(buf41, arg91_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf42, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf41
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [input_54], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf43, arg92_1, arg93_1, arg94_1, arg95_1, 22736, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            assert_size_stride(arg96_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg96_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf44, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            del buf43
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1, arg85_1, arg97_1, arg98_1, arg99_1, arg100_1), ((116, ), (116, ), (116, ), (116, ), (116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = reinterpret_tensor(buf33, (1, 116, 28, 14), (45472, 1, 1624, 116), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [input_48, input_49, input_56, input_57, stack_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_16.run(buf38, arg82_1, arg83_1, arg84_1, arg85_1, buf44, arg97_1, arg98_1, arg99_1, arg100_1, buf45, 45472, stream=raw_stream0)
            del arg100_1
            del arg82_1
            del arg83_1
            del arg84_1
            del arg85_1
            del arg97_1
            del arg98_1
            del arg99_1
            del buf38
            buf46 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_59], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_split_stack_view_17.run(buf45, buf46, 116, 196, stream=raw_stream0)
            assert_size_stride(arg101_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_59], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            buf47 = extern_kernels.convolution(buf46, arg101_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf47, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg101_1
            del buf46
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1, arg105_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_60, input_61], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf48, arg102_1, arg103_1, arg104_1, arg105_1, 22736, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del arg104_1
            del arg105_1
            assert_size_stride(arg106_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60, input_61, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf49 = extern_kernels.convolution(buf48, arg106_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf49, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg106_1
            del buf48
            assert_size_stride_grouped((arg107_1, arg108_1, arg109_1, arg110_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf50 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [input_63], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf50, arg107_1, arg108_1, arg109_1, arg110_1, 22736, stream=raw_stream0)
            del arg107_1
            del arg108_1
            del arg109_1
            del arg110_1
            assert_size_stride(arg111_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_63, input_64], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf51 = extern_kernels.convolution(buf50, arg111_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf51, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg111_1
            del buf50
            assert_size_stride_grouped((arg112_1, arg113_1, arg114_1, arg115_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf52 = reinterpret_tensor(buf32, (1, 116, 28, 14), (45472, 392, 14, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_19.run(buf45, buf51, arg112_1, arg113_1, arg114_1, arg115_1, buf52, 116, 392, stream=raw_stream0)
            del arg112_1
            del arg113_1
            del arg114_1
            del arg115_1
            buf53 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_68], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf52, buf53, 116, 196, stream=raw_stream0)
            assert_size_stride(arg116_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_68], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf54 = extern_kernels.convolution(buf53, arg116_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf54, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg116_1
            del buf53
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1, arg120_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf55 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_69, input_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf55, arg117_1, arg118_1, arg119_1, arg120_1, 22736, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            del arg120_1
            assert_size_stride(arg121_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, input_70, input_71], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf56 = extern_kernels.convolution(buf55, arg121_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf56, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg121_1
            del buf55
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1, arg125_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf57 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [input_72], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf57, arg122_1, arg123_1, arg124_1, arg125_1, 22736, stream=raw_stream0)
            del arg122_1
            del arg123_1
            del arg124_1
            del arg125_1
            assert_size_stride(arg126_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_72, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf58 = extern_kernels.convolution(buf57, arg126_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf58, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg126_1
            del buf57
            assert_size_stride_grouped((arg127_1, arg128_1, arg129_1, arg130_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf59 = reinterpret_tensor(buf45, (1, 116, 28, 14), (45472, 392, 14, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf52, buf58, arg127_1, arg128_1, arg129_1, arg130_1, buf59, 116, 392, stream=raw_stream0)
            del arg127_1
            del arg128_1
            del arg129_1
            del arg130_1
            buf60 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_77], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf59, buf60, 116, 196, stream=raw_stream0)
            assert_size_stride(arg131_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_77], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf61 = extern_kernels.convolution(buf60, arg131_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf61, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg131_1
            del buf60
            assert_size_stride_grouped((arg132_1, arg133_1, arg134_1, arg135_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_78, input_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf62, arg132_1, arg133_1, arg134_1, arg135_1, 22736, stream=raw_stream0)
            del arg132_1
            del arg133_1
            del arg134_1
            del arg135_1
            assert_size_stride(arg136_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_78, input_79, input_80], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf63 = extern_kernels.convolution(buf62, arg136_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf63, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg136_1
            del buf62
            assert_size_stride_grouped((arg137_1, arg138_1, arg139_1, arg140_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf64 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [input_81], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf64, arg137_1, arg138_1, arg139_1, arg140_1, 22736, stream=raw_stream0)
            del arg137_1
            del arg138_1
            del arg139_1
            del arg140_1
            assert_size_stride(arg141_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_81, input_82], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf65 = extern_kernels.convolution(buf64, arg141_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf65, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg141_1
            del buf64
            assert_size_stride_grouped((arg142_1, arg143_1, arg144_1, arg145_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf66 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf59, buf65, arg142_1, arg143_1, arg144_1, arg145_1, buf66, 116, 392, stream=raw_stream0)
            del arg142_1
            del arg143_1
            del arg144_1
            del arg145_1
            buf67 = buf65; del buf65  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_86], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf66, buf67, 116, 196, stream=raw_stream0)
            assert_size_stride(arg146_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_86], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf68 = extern_kernels.convolution(buf67, arg146_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf68, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg146_1
            del buf67
            assert_size_stride_grouped((arg147_1, arg148_1, arg149_1, arg150_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf69 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_87, input_88], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf69, arg147_1, arg148_1, arg149_1, arg150_1, 22736, stream=raw_stream0)
            del arg147_1
            del arg148_1
            del arg149_1
            del arg150_1
            assert_size_stride(arg151_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_87, input_88, input_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf70 = extern_kernels.convolution(buf69, arg151_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf70, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg151_1
            del buf69
            assert_size_stride_grouped((arg152_1, arg153_1, arg154_1, arg155_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_90], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf71, arg152_1, arg153_1, arg154_1, arg155_1, 22736, stream=raw_stream0)
            del arg152_1
            del arg153_1
            del arg154_1
            del arg155_1
            assert_size_stride(arg156_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_90, input_91], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg156_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf72, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg156_1
            del buf71
            assert_size_stride_grouped((arg157_1, arg158_1, arg159_1, arg160_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf73 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf66, buf72, arg157_1, arg158_1, arg159_1, arg160_1, buf73, 116, 392, stream=raw_stream0)
            del arg157_1
            del arg158_1
            del arg159_1
            del arg160_1
            buf74 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_95], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf73, buf74, 116, 196, stream=raw_stream0)
            assert_size_stride(arg161_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_95], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf75 = extern_kernels.convolution(buf74, arg161_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf75, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg161_1
            del buf74
            assert_size_stride_grouped((arg162_1, arg163_1, arg164_1, arg165_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf76 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [input_96, input_97], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf76, arg162_1, arg163_1, arg164_1, arg165_1, 22736, stream=raw_stream0)
            del arg162_1
            del arg163_1
            del arg164_1
            del arg165_1
            assert_size_stride(arg166_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_96, input_97, input_98], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf77 = extern_kernels.convolution(buf76, arg166_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf77, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg166_1
            del buf76
            assert_size_stride_grouped((arg167_1, arg168_1, arg169_1, arg170_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf78 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [input_99], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf78, arg167_1, arg168_1, arg169_1, arg170_1, 22736, stream=raw_stream0)
            del arg167_1
            del arg168_1
            del arg169_1
            del arg170_1
            assert_size_stride(arg171_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_99, input_100], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf79 = extern_kernels.convolution(buf78, arg171_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg171_1
            del buf78
            assert_size_stride_grouped((arg172_1, arg173_1, arg174_1, arg175_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf80 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf73, buf79, arg172_1, arg173_1, arg174_1, arg175_1, buf80, 116, 392, stream=raw_stream0)
            del arg172_1
            del arg173_1
            del arg174_1
            del arg175_1
            buf81 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_104], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf80, buf81, 116, 196, stream=raw_stream0)
            assert_size_stride(arg176_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_104], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg176_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf82, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg176_1
            del buf81
            assert_size_stride_grouped((arg177_1, arg178_1, arg179_1, arg180_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [input_105, input_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf83, arg177_1, arg178_1, arg179_1, arg180_1, 22736, stream=raw_stream0)
            del arg177_1
            del arg178_1
            del arg179_1
            del arg180_1
            assert_size_stride(arg181_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, input_106, input_107], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf84 = extern_kernels.convolution(buf83, arg181_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf84, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg181_1
            del buf83
            assert_size_stride_grouped((arg182_1, arg183_1, arg184_1, arg185_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf85 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_108], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf85, arg182_1, arg183_1, arg184_1, arg185_1, 22736, stream=raw_stream0)
            del arg182_1
            del arg183_1
            del arg184_1
            del arg185_1
            assert_size_stride(arg186_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_108, input_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf86 = extern_kernels.convolution(buf85, arg186_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf86, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            del buf85
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1, arg190_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf87 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf80, buf86, arg187_1, arg188_1, arg189_1, arg190_1, buf87, 116, 392, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            buf88 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_113], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_20.run(buf87, buf88, 116, 196, stream=raw_stream0)
            assert_size_stride(arg191_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_113], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf89 = extern_kernels.convolution(buf88, arg191_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf89, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg191_1
            del buf88
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1, arg195_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf90 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_18.run(buf90, arg192_1, arg193_1, arg194_1, arg195_1, 22736, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            assert_size_stride(arg196_1, (116, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114, input_115, input_116], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf91 = extern_kernels.convolution(buf90, arg196_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=116, bias=None)
            assert_tensor_metadata(buf91, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg196_1
            del buf90
            assert_size_stride_grouped((arg197_1, arg198_1, arg199_1, arg200_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf92 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_117], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_14.run(buf92, arg197_1, arg198_1, arg199_1, arg200_1, 22736, stream=raw_stream0)
            del arg197_1
            del arg198_1
            del arg199_1
            del arg200_1
            assert_size_stride(arg201_1, (116, 116, 1, 1), (116, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_117, input_118], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg201_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 116, 14, 14), (22736, 1, 1624, 116), torch.float32, 'torch.ops.aten.convolution.default')
            del arg201_1
            assert_size_stride_grouped((arg202_1, arg203_1, arg204_1, arg205_1), ((116, ), (116, ), (116, ), (116, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_119, input_120, stack_11], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_21.run(buf87, buf93, arg202_1, arg203_1, arg204_1, arg205_1, buf94, 116, 392, stream=raw_stream0)
            del arg202_1
            del arg203_1
            del arg204_1
            del arg205_1
            buf95 = reinterpret_tensor(buf87, (1, 232, 14, 14), (45472, 1, 3248, 232), 0); del buf87  # reuse
            buf99 = reinterpret_tensor(buf30, (1, 232, 14, 14), (45472, 1, 3248, 232), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_119, input_120, stack_11, input_121, input_122, input_127], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_22.run(buf94, buf95, buf99, 232, 196, stream=raw_stream0)
            del buf94
            assert_size_stride(arg206_1, (232, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_119, input_120, stack_11, input_121, input_122], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf96 = extern_kernels.convolution(buf95, arg206_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=232, bias=None)
            assert_tensor_metadata(buf96, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg206_1
            del buf95
            assert_size_stride_grouped((arg207_1, arg208_1, arg209_1, arg210_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf97 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_123], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf97, arg207_1, arg208_1, arg209_1, arg210_1, 11368, stream=raw_stream0)
            del arg207_1
            del arg208_1
            del arg209_1
            del arg210_1
            assert_size_stride(arg211_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123, input_124], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf98 = extern_kernels.convolution(buf97, arg211_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf98, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg211_1
            del buf97
            assert_size_stride(arg216_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_4, input_58, chunk_3, input_65, input_66, stack_5, input_67, chunk_4, input_74, input_75, stack_6, input_76, chunk_5, input_83, input_84, stack_7, input_85, chunk_6, input_92, input_93, stack_8, input_94, chunk_7, input_101, input_102, stack_9, input_103, chunk_8, input_110, input_111, stack_10, input_112, chunk_9, input_119, input_120, stack_11, input_121, input_127], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg216_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf100, (1, 232, 14, 14), (45472, 1, 3248, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg216_1
            del buf99
            assert_size_stride_grouped((arg217_1, arg218_1, arg219_1, arg220_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf100; del buf100  # reuse
            # Topologically Sorted Source Nodes: [input_128, input_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_24.run(buf101, arg217_1, arg218_1, arg219_1, arg220_1, 45472, stream=raw_stream0)
            del arg217_1
            del arg218_1
            del arg219_1
            del arg220_1
            assert_size_stride(arg221_1, (232, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_128, input_129, input_130], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf102 = extern_kernels.convolution(buf101, arg221_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=232, bias=None)
            assert_tensor_metadata(buf102, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg221_1
            del buf101
            assert_size_stride_grouped((arg222_1, arg223_1, arg224_1, arg225_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf103 = buf102; del buf102  # reuse
            # Topologically Sorted Source Nodes: [input_131], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf103, arg222_1, arg223_1, arg224_1, arg225_1, 11368, stream=raw_stream0)
            del arg222_1
            del arg223_1
            del arg224_1
            del arg225_1
            assert_size_stride(arg226_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_131, input_132], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf104 = extern_kernels.convolution(buf103, arg226_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf104, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg226_1
            del buf103
            assert_size_stride_grouped((arg212_1, arg213_1, arg214_1, arg215_1, arg227_1, arg228_1, arg229_1, arg230_1), ((232, ), (232, ), (232, ), (232, ), (232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf105 = reinterpret_tensor(buf93, (1, 232, 14, 7), (22736, 1, 1624, 232), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [input_125, input_126, input_133, input_134, stack_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.stack]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_stack_25.run(buf98, arg212_1, arg213_1, arg214_1, arg215_1, buf104, arg227_1, arg228_1, arg229_1, arg230_1, buf105, 22736, stream=raw_stream0)
            del arg212_1
            del arg213_1
            del arg214_1
            del arg215_1
            del arg227_1
            del arg228_1
            del arg229_1
            del arg230_1
            del buf104
            buf106 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_136], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_split_stack_view_26.run(buf105, buf106, 232, 49, stream=raw_stream0)
            assert_size_stride(arg231_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_136], Original ATen: [aten.stack, aten.view, aten.split, aten.convolution]
            buf107 = extern_kernels.convolution(buf106, arg231_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg231_1
            del buf106
            assert_size_stride_grouped((arg232_1, arg233_1, arg234_1, arg235_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf108 = buf107; del buf107  # reuse
            # Topologically Sorted Source Nodes: [input_137, input_138], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_27.run(buf108, arg232_1, arg233_1, arg234_1, arg235_1, 11368, stream=raw_stream0)
            del arg232_1
            del arg233_1
            del arg234_1
            del arg235_1
            assert_size_stride(arg236_1, (232, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_137, input_138, input_139], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf109 = extern_kernels.convolution(buf108, arg236_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=232, bias=None)
            assert_tensor_metadata(buf109, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg236_1
            del buf108
            assert_size_stride_grouped((arg237_1, arg238_1, arg239_1, arg240_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf110 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [input_140], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf110, arg237_1, arg238_1, arg239_1, arg240_1, 11368, stream=raw_stream0)
            del arg237_1
            del arg238_1
            del arg239_1
            del arg240_1
            assert_size_stride(arg241_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_140, input_141], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf111 = extern_kernels.convolution(buf110, arg241_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf111, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg241_1
            del buf110
            assert_size_stride_grouped((arg242_1, arg243_1, arg244_1, arg245_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf112 = reinterpret_tensor(buf92, (1, 232, 14, 7), (22736, 98, 7, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_28.run(buf105, buf111, arg242_1, arg243_1, arg244_1, arg245_1, buf112, 232, 98, stream=raw_stream0)
            del arg242_1
            del arg243_1
            del arg244_1
            del arg245_1
            buf113 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_145], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29.run(buf112, buf113, 232, 49, stream=raw_stream0)
            assert_size_stride(arg246_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_145], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf114 = extern_kernels.convolution(buf113, arg246_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf114, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg246_1
            del buf113
            assert_size_stride_grouped((arg247_1, arg248_1, arg249_1, arg250_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf115 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_27.run(buf115, arg247_1, arg248_1, arg249_1, arg250_1, 11368, stream=raw_stream0)
            del arg247_1
            del arg248_1
            del arg249_1
            del arg250_1
            assert_size_stride(arg251_1, (232, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_146, input_147, input_148], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf116 = extern_kernels.convolution(buf115, arg251_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=232, bias=None)
            assert_tensor_metadata(buf116, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg251_1
            del buf115
            assert_size_stride_grouped((arg252_1, arg253_1, arg254_1, arg255_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf117 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [input_149], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf117, arg252_1, arg253_1, arg254_1, arg255_1, 11368, stream=raw_stream0)
            del arg252_1
            del arg253_1
            del arg254_1
            del arg255_1
            assert_size_stride(arg256_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_149, input_150], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf118 = extern_kernels.convolution(buf117, arg256_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf118, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg256_1
            del buf117
            assert_size_stride_grouped((arg257_1, arg258_1, arg259_1, arg260_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf119 = reinterpret_tensor(buf105, (1, 232, 14, 7), (22736, 98, 7, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30.run(buf112, buf118, arg257_1, arg258_1, arg259_1, arg260_1, buf119, 232, 98, stream=raw_stream0)
            del arg257_1
            del arg258_1
            del arg259_1
            del arg260_1
            buf120 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_154], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_29.run(buf119, buf120, 232, 49, stream=raw_stream0)
            assert_size_stride(arg261_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_154], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf121 = extern_kernels.convolution(buf120, arg261_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf121, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg261_1
            del buf120
            assert_size_stride_grouped((arg262_1, arg263_1, arg264_1, arg265_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf122 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [input_155, input_156], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_27.run(buf122, arg262_1, arg263_1, arg264_1, arg265_1, 11368, stream=raw_stream0)
            del arg262_1
            del arg263_1
            del arg264_1
            del arg265_1
            assert_size_stride(arg266_1, (232, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_155, input_156, input_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf123 = extern_kernels.convolution(buf122, arg266_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=232, bias=None)
            assert_tensor_metadata(buf123, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg266_1
            del buf122
            assert_size_stride_grouped((arg267_1, arg268_1, arg269_1, arg270_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf124 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_158], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf124, arg267_1, arg268_1, arg269_1, arg270_1, 11368, stream=raw_stream0)
            del arg267_1
            del arg268_1
            del arg269_1
            del arg270_1
            assert_size_stride(arg271_1, (232, 232, 1, 1), (232, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_158, input_159], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf125 = extern_kernels.convolution(buf124, arg271_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf125, (1, 232, 7, 7), (11368, 1, 1624, 232), torch.float32, 'torch.ops.aten.convolution.default')
            del arg271_1
            del buf124
            assert_size_stride_grouped((arg272_1, arg273_1, arg274_1, arg275_1), ((232, ), (232, ), (232, ), (232, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf126 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_160, input_161, stack_15], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_split_stack_view_30.run(buf119, buf125, arg272_1, arg273_1, arg274_1, arg275_1, buf126, 232, 98, stream=raw_stream0)
            del arg272_1
            del arg273_1
            del arg274_1
            del arg275_1
            del buf125
            buf127 = reinterpret_tensor(buf119, (1, 464, 7, 7), (22736, 1, 3248, 464), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_160, input_161, stack_15, input_162, input_163], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_split_stack_view_31.run(buf126, buf127, 464, 49, stream=raw_stream0)
            del buf126
            assert_size_stride(arg276_1, (1024, 464, 1, 1), (464, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [stack_12, input_135, chunk_10, input_142, input_143, stack_13, input_144, chunk_11, input_151, input_152, stack_14, input_153, chunk_12, input_160, input_161, stack_15, input_162, input_163], Original ATen: [aten.stack, aten.view, aten.split, aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg276_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf128, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg276_1
            del buf127
            assert_size_stride_grouped((arg277_1, arg278_1, arg279_1, arg280_1), ((1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf129 = empty_strided_cuda((1, 1024), (1024, 1), torch.float32)
            buf130 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_164, input_165, x_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_32.run(buf130, buf128, arg277_1, arg278_1, arg279_1, arg280_1, 1024, 49, stream=raw_stream0)
            del arg277_1
            del arg278_1
            del arg279_1
            del arg280_1
            del buf128
            assert_size_stride_grouped((arg282_1, arg281_1), ((1000, ), (1000, 1024)), ((1, ), (1024, 1)), 'input')
            buf131 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_164, input_165, x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean, aten.t, aten.addmm]
            extern_kernels.addmm(arg282_1, buf130, reinterpret_tensor(arg281_1, (1024, 1000), (1, 1024), 0), alpha=1, beta=1, out=buf131)
            del arg281_1
            del arg282_1
            del buf130
        return (buf131, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((24, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((24, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((58, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((58, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((58, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((58, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((58, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((58, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((58, 58, 1, 1), (58, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((58, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((116, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((116, 116, 1, 1), (116, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((116, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((232, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((232, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((232, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((232, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((232, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((232, 232, 1, 1), (232, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((232, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((1024, 464, 1, 1), (464, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((1000, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

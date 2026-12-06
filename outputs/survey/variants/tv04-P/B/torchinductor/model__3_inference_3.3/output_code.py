# AOT ID: ['3_inference']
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


# kernel path: /workspace/work/survey/cache/j6/cj66tktkldrhtvpmo7ywmp2irzdxtpij3p5d7p4rs2afvfnohtyx.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg1_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/om/comh6nx5sdep7emqpx6vaqrmyjejl6jaxpo6cezcsu64e5ec65wz.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[32, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 6912, 'x': 3456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 96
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


# kernel path: /workspace/work/survey/cache/bd/cbdpjqazmsm7c323xpwbczt6xr2hnm7rocm45j3jtustompzuzfx.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_3 => relu
# Graph fragment:
#   %convolution : Tensor "f32[1, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %unsqueeze : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_1,), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h3/ch3bccrl27g4dbgta2qyzkpfyqqkawzwaptni5xr6ugj4jxy7dhm.py
# Topologically Sorted Source Nodes: [input_7, input_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_7 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   input_8 => relu_1
# Graph fragment:
#   %convolution_2 : Tensor "f32[1, 48, 112, 112][602112, 1, 5376, 48]cuda:0" = PlaceHolder[target=convolution_2]
#   %arg12_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg14_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %unsqueeze_16 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_23), kwargs = {})
#   %relu_1 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_5,), kwargs = {})
#   return %relu_1
triton_poi_fused__native_batch_norm_legit_no_training_relu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7226112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 602112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c7/cc7lpj4inhtek5wkmbszm7nmgua64ie43rliiud5kzztdapjzhvp.py
# Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_7 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   input_8 => relu_1
#   input_9 => convolution_3
# Graph fragment:
#   %arg16_1 : Tensor "f32[48, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg16_1]
#   %unsqueeze_16 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_23), kwargs = {})
#   %relu_1 : Tensor "f32[1, 48, 112, 112][602112, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_5,), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg16_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 6), kwargs = {})
#   return %buf7
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 27648, 'x': 13824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_4(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 384
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 8)
    y1 = yindex // 8
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 8*x2 + 72*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/26/c26ypfnkskd4rallyih3e34ujtc4gpwu5ew3yhwa77dz2vnjyjdl.py
# Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_10 => add_6, add_7, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_11 => relu_2
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg17_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %unsqueeze_24 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %add_6 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg20_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_7 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   %relu_2 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_7,), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1807104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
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


# kernel path: /workspace/work/survey/cache/sw/cswnv4trxvi4j6cil6esiq2oql3fyzcgmw43n2dtxylk7rhvcgnm.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %relu_2 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=relu_2]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   return %buf10
triton_red_fused_mean_6 = async_compile.triton('triton_red_fused_mean_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 611712, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_6(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1200
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 48
    x0 = (xindex % 48)
    _tmp5 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 126*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 48*(((r0_2 + 126*x1) % 3136))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp6 = _tmp5 + tmp4
        _tmp5 = tl.where(r0_mask & xmask, tmp6, _tmp5)
    tmp5 = tl.sum(_tmp5, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o4/co4w56nbjcztyfifgho3xg2nrw3f75bbfhjvzyggv2gueckryyzl.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %buf10 : Tensor "f32[1, 48, 1, 1, 25][1200, 1, 1200, 1200, 48]cuda:0" = PlaceHolder[target=buf10]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   return %buf11
triton_per_fused_mean_7 = async_compile.triton('triton_per_fused_mean_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5184, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_7(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 25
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 48*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zu/czuf5pxgy7atdbn36tuawg62d6odzr5x7dbolxwvg4hf6jdpqmj6.py
# Topologically Sorted Source Nodes: [scale, v, getitem, flatten_1, mul, y], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_1 => view_1
#   getitem => unsqueeze_32
#   mul => mul_8
#   scale => mean
#   v => view
#   y => sum_1
# Graph fragment:
#   %buf11 : Tensor "f32[1, 48, 1, 1][48, 1, 48, 48]cuda:0" = PlaceHolder[target=buf11]
#   %arg21_1 : Tensor "f32[8, 48, 1, 1][48, 1, 1, 1]cuda:0" = PlaceHolder[target=arg21_1]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   %view : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [1, 48]), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[1, 1, 48][48, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view, 1), kwargs = {})
#   %view_1 : Tensor "f32[8, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg21_1, [8, 48]), kwargs = {})
#   %mul_8 : Tensor "f32[1, 8, 48][384, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_32, %view_1), kwargs = {})
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_8, [-1]), kwargs = {})
#   return %sum_1
triton_per_fused_mean_mul_sum_unsqueeze_view_8 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 64, 'r0_': 1728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_8(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8
    r0_numel = 48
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 3136.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5e/c5eicdruwpl3ikmx6mkrxngqg5kexca3273zwbk35xi43hjlmaxv.py
# Topologically Sorted Source Nodes: [y_1, scale_1, scale_2, v_1, getitem_2, flatten_3, mul_1, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_3 => view_3
#   getitem_2 => unsqueeze_35
#   mul_1 => mul_9
#   scale_1 => unsqueeze_33, unsqueeze_34
#   scale_2 => relu_3
#   v_1 => view_2
#   y_1 => add_8
#   y_2 => sum_2
# Graph fragment:
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %arg22_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[48, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=arg23_1]
#   %add_8 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_1, %arg22_1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_8, 2), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_33, 3), kwargs = {})
#   %relu_3 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_34,), kwargs = {})
#   %view_2 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_3, [1, 8]), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[1, 1, 8][8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_2, 1), kwargs = {})
#   %view_3 : Tensor "f32[48, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg23_1, [48, 8]), kwargs = {})
#   %mul_9 : Tensor "f32[1, 48, 8][384, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_35, %view_3), kwargs = {})
#   %sum_2 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_9, [-1]), kwargs = {})
#   return %sum_2
triton_per_fused_add_mul_relu_sum_unsqueeze_view_9 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 384, 'r0_': 1600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_9(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 8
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 8*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bp/cbpbgp63ts6dc7w3cfbjx63npivlv3xll5nzzn75s4ofdobxvmod.py
# Topologically Sorted Source Nodes: [y_3, scale_3, scale_4, input_12], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_12 => mul_10
#   scale_3 => unsqueeze_36, unsqueeze_37
#   scale_4 => sigmoid
#   y_3 => add_9
# Graph fragment:
#   %sum_2 : Tensor "f32[1, 48][48, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %arg24_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %relu_2 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=relu_2]
#   %add_9 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_2, %arg24_1), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 2), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, 3), kwargs = {})
#   %sigmoid : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_37,), kwargs = {})
#   %mul_10 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid, %relu_2), kwargs = {})
#   return %mul_10
triton_poi_fused_add_mul_sigmoid_unsqueeze_10 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_unsqueeze_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_unsqueeze_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1806720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_unsqueeze_10(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 48)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = tmp3 * tmp4
    tl.store(in_out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5a/c5aenx6bcl2dhft442m7iunvjkgb7y4uzw3afl6x5tafxx74ruuk.py
# Topologically Sorted Source Nodes: [input_5, input_14, x, input_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_14 => add_10, add_11, mul_11, mul_12, rsqrt_4, sub_4, unsqueeze_38, unsqueeze_39, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45
#   input_15 => relu_4
#   input_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   x => add_12
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %convolution_4 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg26_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %add_12 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=add_12]
#   %unsqueeze_8 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_2 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_3 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg26_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_39), kwargs = {})
#   %add_10 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %unsqueeze_40 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_41), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg28_1, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %add_11 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %unsqueeze_45), kwargs = {})
#   %add_12 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %add_11), kwargs = {})
#   %relu_4 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_12,), kwargs = {})
#   return %add_12,%relu_4
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2409984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp14 = tmp12 - tmp13
    tmp16 = tmp15 + tmp4
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp14 * tmp17
    tmp20 = tmp18 * tmp19
    tmp22 = tmp20 + tmp21
    tmp23 = tmp11 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z7/cz7h3wl2at3bfx7c2yavgcpwufjt7wjsrca5jtxlfpr4f4dxkppc.py
# Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_19 => add_15, add_16, mul_15, mul_16, rsqrt_6, sub_6, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61
#   input_20 => relu_5
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 104, 56, 56][326144, 1, 5824, 104]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg36_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %arg39_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %unsqueeze_54 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg36_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_55), kwargs = {})
#   %add_15 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg37_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_57), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_15, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %add_16 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_16, %unsqueeze_61), kwargs = {})
#   %relu_5 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_16,), kwargs = {})
#   return %relu_5
triton_poi_fused__native_batch_norm_legit_no_training_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3915392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 326144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 104)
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


# kernel path: /workspace/work/survey/cache/4x/c4xniqkkrxamuuzxaa2gtc3sl3eefnwtkamxny6tx5dpckvkbdg2.py
# Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_19 => add_15, add_16, mul_15, mul_16, rsqrt_6, sub_6, unsqueeze_54, unsqueeze_55, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61
#   input_20 => relu_5
#   input_21 => convolution_7
# Graph fragment:
#   %arg40_1 : Tensor "f32[104, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg40_1]
#   %unsqueeze_54 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg36_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_55), kwargs = {})
#   %add_15 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg37_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_57), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_15, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %add_16 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_16, %unsqueeze_61), kwargs = {})
#   %relu_5 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_16,), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_5, %arg40_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 13), kwargs = {})
#   return %buf21
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 59904, 'x': 29952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 832
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 8)
    y1 = yindex // 8
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 8*x2 + 72*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yb/cyb4biuxuh3omjloq7saenn5jziob6j5oyreqihflp3jdxvved3c.py
# Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_22 => add_17, add_18, mul_17, mul_18, rsqrt_7, sub_7, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69
#   input_23 => relu_6
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg41_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %unsqueeze_62 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg41_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_63), kwargs = {})
#   %add_17 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_65), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %unsqueeze_69), kwargs = {})
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_18,), kwargs = {})
#   return %relu_6
triton_poi_fused__native_batch_norm_legit_no_training_relu_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 980096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 81536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 104)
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


# kernel path: /workspace/work/survey/cache/jc/cjcws5epls336qvfoecrdwey5g3nqes2jvpiv2srfccrhyufrppz.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_6]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf24
triton_red_fused_mean_15 = async_compile.triton('triton_red_fused_mean_15', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 331968, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_15(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 728
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 104)
    x1 = xindex // 104
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 104*r0_2 + 11648*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dx/cdxakwdrxz45hqisewtcy7lrtjgoqynx23fquzo262j7c3zoapt4.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %buf24 : Tensor "f32[1, 104, 1, 1, 7][728, 1, 728, 728, 104]cuda:0" = PlaceHolder[target=buf24]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf25
triton_per_fused_mean_16 = async_compile.triton('triton_per_fused_mean_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3744, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_16(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 104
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 104*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dh/cdhgvnqutjocrblyrw76qp372eo73j3j4aotc2nehenwil3uqw7g.py
# Topologically Sorted Source Nodes: [scale_5, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_5 => view_5
#   getitem_4 => unsqueeze_70
#   mul_3 => mul_19
#   scale_5 => mean_1
#   v_2 => view_4
#   y_4 => sum_3
# Graph fragment:
#   %buf25 : Tensor "f32[1, 104, 1, 1][104, 1, 104, 104]cuda:0" = PlaceHolder[target=buf25]
#   %arg45_1 : Tensor "f32[12, 104, 1, 1][104, 1, 1, 1]cuda:0" = PlaceHolder[target=arg45_1]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   %view_4 : Tensor "f32[1, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [1, 104]), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[1, 1, 104][104, 104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_4, 1), kwargs = {})
#   %view_5 : Tensor "f32[12, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg45_1, [12, 104]), kwargs = {})
#   %mul_19 : Tensor "f32[1, 12, 104][1248, 104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_70, %view_5), kwargs = {})
#   %sum_3 : Tensor "f32[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_19, [-1]), kwargs = {})
#   return %sum_3
triton_per_fused_mean_mul_sum_unsqueeze_view_17 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 96, 'r0_': 5408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_17(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 12
    r0_numel = 104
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 104*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 784.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ly/clyldudtb4vvoqo54u6qsv6urmuvqac42juiwvysxf6qe5vq3yfp.py
# Topologically Sorted Source Nodes: [y_5, scale_6, scale_7, v_3, getitem_6, flatten_7, mul_4, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_7 => view_7
#   getitem_6 => unsqueeze_73
#   mul_4 => mul_20
#   scale_6 => unsqueeze_71, unsqueeze_72
#   scale_7 => relu_7
#   v_3 => view_6
#   y_5 => add_19
#   y_6 => sum_4
# Graph fragment:
#   %sum_3 : Tensor "f32[1, 12][12, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %arg46_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %arg47_1 : Tensor "f32[104, 12, 1, 1][12, 1, 1, 1]cuda:0" = PlaceHolder[target=arg47_1]
#   %add_19 : Tensor "f32[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_3, %arg46_1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[1, 12, 1][12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_19, 2), kwargs = {})
#   %unsqueeze_72 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_71, 3), kwargs = {})
#   %relu_7 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_72,), kwargs = {})
#   %view_6 : Tensor "f32[1, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_7, [1, 12]), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[1, 1, 12][12, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_6, 1), kwargs = {})
#   %view_7 : Tensor "f32[104, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg47_1, [104, 12]), kwargs = {})
#   %mul_20 : Tensor "f32[1, 104, 12][1248, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_73, %view_7), kwargs = {})
#   %sum_4 : Tensor "f32[1, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_20, [-1]), kwargs = {})
#   return %sum_4
triton_per_fused_add_mul_relu_sum_unsqueeze_view_18 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 832, 'r0_': 5088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_18(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 104
    r0_numel = 12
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 12*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jo/cjokjiibxfxxmiyp4c5n4z4c7l6sif2g52nakmu3ueu2xqobwqtk.py
# Topologically Sorted Source Nodes: [y_7, scale_8, scale_9, input_24], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_24 => mul_21
#   scale_8 => unsqueeze_74, unsqueeze_75
#   scale_9 => sigmoid_1
#   y_7 => add_20
# Graph fragment:
#   %sum_4 : Tensor "f32[1, 104][104, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %arg48_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_6]
#   %add_20 : Tensor "f32[1, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, %arg48_1), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[1, 104, 1][104, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_20, 2), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, 3), kwargs = {})
#   %sigmoid_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_75,), kwargs = {})
#   %mul_21 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_1, %relu_6), kwargs = {})
#   return %mul_21
triton_poi_fused_add_mul_sigmoid_unsqueeze_19 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_unsqueeze_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_unsqueeze_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 979264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_unsqueeze_19(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 81536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 104)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = tmp3 * tmp4
    tl.store(in_out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rp/crper5bpppb4hdmsaumuqfweige5xichhu4ijzqscs5i3nvk6tp2.py
# Topologically Sorted Source Nodes: [input_17, input_26, x_1, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_17 => add_13, add_14, mul_13, mul_14, rsqrt_5, sub_5, unsqueeze_46, unsqueeze_47, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53
#   input_26 => add_21, add_22, mul_22, mul_23, rsqrt_8, sub_8, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83
#   input_27 => relu_8
#   x_1 => add_23
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg31_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %arg32_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %convolution_8 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg50_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %arg53_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %add_23 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=add_23]
#   %unsqueeze_46 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg31_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_47), kwargs = {})
#   %add_13 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg32_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_48 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_49), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg33_1, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %unsqueeze_53), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg50_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_77), kwargs = {})
#   %add_21 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg51_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_79), kwargs = {})
#   %unsqueeze_80 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_81), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg53_1, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %add_22 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_83), kwargs = {})
#   %add_23 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %add_22), kwargs = {})
#   %relu_8 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_23,), kwargs = {})
#   return %add_23,%relu_8
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_20 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1307904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 81536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 104)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp14 = tmp12 - tmp13
    tmp16 = tmp15 + tmp4
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp14 * tmp17
    tmp20 = tmp18 * tmp19
    tmp22 = tmp20 + tmp21
    tmp23 = tmp11 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ay/cayyce7z3zwhrequ2sjflhgofwu6po3xw7ddcghk2s7e43p5j5z5.py
# Topologically Sorted Source Nodes: [scale_10, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_9 => view_9
#   getitem_8 => unsqueeze_100
#   mul_6 => mul_28
#   scale_10 => mean_2
#   v_4 => view_8
#   y_8 => sum_5
# Graph fragment:
#   %buf38 : Tensor "f32[1, 104, 1, 1][104, 1, 104, 104]cuda:0" = PlaceHolder[target=buf38]
#   %arg64_1 : Tensor "f32[26, 104, 1, 1][104, 1, 1, 1]cuda:0" = PlaceHolder[target=arg64_1]
#   %mean_2 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_10, [-1, -2], True), kwargs = {})
#   %view_8 : Tensor "f32[1, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_2, [1, 104]), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[1, 1, 104][104, 104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_8, 1), kwargs = {})
#   %view_9 : Tensor "f32[26, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg64_1, [26, 104]), kwargs = {})
#   %mul_28 : Tensor "f32[1, 26, 104][2704, 104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_100, %view_9), kwargs = {})
#   %sum_5 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_28, [-1]), kwargs = {})
#   return %sum_5
triton_per_fused_mean_mul_sum_unsqueeze_view_21 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 208, 'r0_': 11232}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_21(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 26
    r0_numel = 104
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 104*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 784.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zl/czlf3x5evkwmdh2iwjs2lgs47i5jjywjf6w3unyf6uh53affom3i.py
# Topologically Sorted Source Nodes: [y_9, scale_11, scale_12, v_5, getitem_10, flatten_11, mul_7, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_11 => view_11
#   getitem_10 => unsqueeze_103
#   mul_7 => mul_29
#   scale_11 => unsqueeze_101, unsqueeze_102
#   scale_12 => relu_11
#   v_5 => view_10
#   y_10 => sum_6
#   y_9 => add_28
# Graph fragment:
#   %sum_5 : Tensor "f32[1, 26][26, 1]cuda:0" = PlaceHolder[target=sum_5]
#   %arg65_1 : Tensor "f32[26][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %arg66_1 : Tensor "f32[104, 26, 1, 1][26, 1, 1, 1]cuda:0" = PlaceHolder[target=arg66_1]
#   %add_28 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_5, %arg65_1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[1, 26, 1][26, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_28, 2), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_101, 3), kwargs = {})
#   %relu_11 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_102,), kwargs = {})
#   %view_10 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_11, [1, 26]), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[1, 1, 26][26, 26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_10, 1), kwargs = {})
#   %view_11 : Tensor "f32[104, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg66_1, [104, 26]), kwargs = {})
#   %mul_29 : Tensor "f32[1, 104, 26][2704, 26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_103, %view_11), kwargs = {})
#   %sum_6 : Tensor "f32[1, 104][104, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_29, [-1]), kwargs = {})
#   return %sum_6
triton_per_fused_add_mul_relu_sum_unsqueeze_view_22 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 832, 'r0_': 11024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_22(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 104
    r0_numel = 26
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 26*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vx/cvxlw53r7edue7abhdkn6mf5vokkovwmaomvffitspsrs2pzmf7w.py
# Topologically Sorted Source Nodes: [input_36, x_2, input_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_36 => add_30, add_31, mul_31, mul_32, rsqrt_11, sub_11, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111, unsqueeze_112, unsqueeze_113
#   input_37 => relu_12
#   x_2 => add_32
# Graph fragment:
#   %relu_8 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_8]
#   %convolution_11 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg69_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %arg72_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %unsqueeze_106 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg69_1, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_107), kwargs = {})
#   %add_30 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg70_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_31 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %unsqueeze_111), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %add_31 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_32, %unsqueeze_113), kwargs = {})
#   %add_32 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_8, %add_31), kwargs = {})
#   %relu_12 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_32,), kwargs = {})
#   return %relu_12
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1306240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 81536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 104)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp5 = tl.full([1], 1e-05, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = libdevice.rsqrt(tmp6)
    tmp8 = tmp3 * tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tmp13 = tmp0 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m7/cm7j6dtovl5qwfqiffphapsykf4fc6crf7quj6dtoh2myuadnbo7.py
# Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_51 => add_44, add_45, mul_44, mul_45, rsqrt_16, sub_16, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   input_52 => relu_17
# Graph fragment:
#   %convolution_16 : Tensor "f32[1, 208, 28, 28][163072, 1, 5824, 208]cuda:0" = PlaceHolder[target=convolution_16]
#   %arg98_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %arg101_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg101_1]
#   %unsqueeze_152 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg98_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_153), kwargs = {})
#   %add_44 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg99_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_159), kwargs = {})
#   %relu_17 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   return %relu_17
triton_poi_fused__native_batch_norm_legit_no_training_relu_24 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1960192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 163072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 208)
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


# kernel path: /workspace/work/survey/cache/ck/cckyjdvqiz5elilqtxcv357hndhke5hxmlsm5p724wx4nnzom4od.py
# Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_51 => add_44, add_45, mul_44, mul_45, rsqrt_16, sub_16, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   input_52 => relu_17
#   input_53 => convolution_17
# Graph fragment:
#   %arg102_1 : Tensor "f32[208, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg102_1]
#   %unsqueeze_152 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg98_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_153), kwargs = {})
#   %add_44 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg99_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_159), kwargs = {})
#   %relu_17 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_45,), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_17, %arg102_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 26), kwargs = {})
#   return %buf59
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 2048, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 119808, 'x': 59904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1664
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 8)
    y1 = yindex // 8
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 8*x2 + 72*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bd/cbdsmsvg7vmf4qbmynyojegagbnucauzq7kcqwejq7rfr5ygqh3b.py
# Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_54 => add_46, add_47, mul_46, mul_47, rsqrt_17, sub_17, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   input_55 => relu_18
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg103_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %unsqueeze_160 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg103_1, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %unsqueeze_161), kwargs = {})
#   %add_46 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %mul_47 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %unsqueeze_165), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %add_47 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %unsqueeze_167), kwargs = {})
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_47,), kwargs = {})
#   return %relu_18
triton_poi_fused__native_batch_norm_legit_no_training_relu_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 492544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 208)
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


# kernel path: /workspace/work/survey/cache/pt/cptyyhal4b7qyqy7k73m7lv2hqaepqj6dvfpp3jmu737llkkgkyw.py
# Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_20 => mean_4
# Graph fragment:
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_18]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   return %buf62
triton_red_fused_mean_27 = async_compile.triton('triton_red_fused_mean_27', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 166400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_27(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 416
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 208)
    x1 = xindex // 208
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 208*r0_2 + 20384*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hk/chkhlge27xo5lwvefp5adopl4pifs2di2tnwensg7yjlgo2a35d4.py
# Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_20 => mean_4
# Graph fragment:
#   %buf62 : Tensor "f32[1, 208, 1, 1, 2][416, 1, 416, 416, 208]cuda:0" = PlaceHolder[target=buf62]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   return %buf63
triton_per_fused_mean_28 = async_compile.triton('triton_per_fused_mean_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3328, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_28(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 208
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
    tmp0 = tl.load(in_ptr0 + (x0 + 208*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y6/cy6gy5cfqxyh5yik56fa2aq2f6gpvl56tkvhiox7iuyn2uuyhfuc.py
# Topologically Sorted Source Nodes: [scale_20, v_8, getitem_16, flatten_17, mul_12, y_16], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_17 => view_17
#   getitem_16 => unsqueeze_168
#   mul_12 => mul_48
#   scale_20 => mean_4
#   v_8 => view_16
#   y_16 => sum_9
# Graph fragment:
#   %buf63 : Tensor "f32[1, 208, 1, 1][208, 1, 208, 208]cuda:0" = PlaceHolder[target=buf63]
#   %arg107_1 : Tensor "f32[26, 208, 1, 1][208, 1, 1, 1]cuda:0" = PlaceHolder[target=arg107_1]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   %view_16 : Tensor "f32[1, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_4, [1, 208]), kwargs = {})
#   %unsqueeze_168 : Tensor "f32[1, 1, 208][208, 208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_16, 1), kwargs = {})
#   %view_17 : Tensor "f32[26, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg107_1, [26, 208]), kwargs = {})
#   %mul_48 : Tensor "f32[1, 26, 208][5408, 208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_168, %view_17), kwargs = {})
#   %sum_9 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_48, [-1]), kwargs = {})
#   return %sum_9
triton_per_fused_mean_mul_sum_unsqueeze_view_29 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 208, 'r0_': 22464}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_29(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 26
    r0_numel = 208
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 208*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 196.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mn/cmnicf2vaolrvkshlnlwnn743tvceysfe3zbsljzfnwqpkxgssuc.py
# Topologically Sorted Source Nodes: [y_17, scale_21, scale_22, v_9, getitem_18, flatten_19, mul_13, y_18], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_19 => view_19
#   getitem_18 => unsqueeze_171
#   mul_13 => mul_49
#   scale_21 => unsqueeze_169, unsqueeze_170
#   scale_22 => relu_19
#   v_9 => view_18
#   y_17 => add_48
#   y_18 => sum_10
# Graph fragment:
#   %sum_9 : Tensor "f32[1, 26][26, 1]cuda:0" = PlaceHolder[target=sum_9]
#   %arg108_1 : Tensor "f32[26][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %arg109_1 : Tensor "f32[208, 26, 1, 1][26, 1, 1, 1]cuda:0" = PlaceHolder[target=arg109_1]
#   %add_48 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_9, %arg108_1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[1, 26, 1][26, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_48, 2), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_169, 3), kwargs = {})
#   %relu_19 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_170,), kwargs = {})
#   %view_18 : Tensor "f32[1, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_19, [1, 26]), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[1, 1, 26][26, 26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_18, 1), kwargs = {})
#   %view_19 : Tensor "f32[208, 26][26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg109_1, [208, 26]), kwargs = {})
#   %mul_49 : Tensor "f32[1, 208, 26][5408, 26, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_171, %view_19), kwargs = {})
#   %sum_10 : Tensor "f32[1, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_49, [-1]), kwargs = {})
#   return %sum_10
triton_per_fused_add_mul_relu_sum_unsqueeze_view_30 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1664, 'r0_': 21840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_30(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 208
    r0_numel = 26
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 26*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wp/cwpzey3fc3yqxhzozkuf6mdwqawusavsvtnu6klzhqbeujg6vzcw.py
# Topologically Sorted Source Nodes: [y_19, scale_23, scale_24, input_56], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_56 => mul_50
#   scale_23 => unsqueeze_172, unsqueeze_173
#   scale_24 => sigmoid_4
#   y_19 => add_49
# Graph fragment:
#   %sum_10 : Tensor "f32[1, 208][208, 1]cuda:0" = PlaceHolder[target=sum_10]
#   %arg110_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_18]
#   %add_49 : Tensor "f32[1, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_10, %arg110_1), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[1, 208, 1][208, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_49, 2), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, 3), kwargs = {})
#   %sigmoid_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_173,), kwargs = {})
#   %mul_50 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_4, %relu_18), kwargs = {})
#   return %mul_50
triton_poi_fused_add_mul_sigmoid_unsqueeze_31 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_unsqueeze_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_unsqueeze_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 490880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_unsqueeze_31(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 208)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = tmp3 * tmp4
    tl.store(in_out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7j/c7jph3c3gdfkkxfbdgnja4pd2lb2tkoa56xdro2nm3uwiqqccc6o.py
# Topologically Sorted Source Nodes: [input_49, input_58, x_4, input_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_49 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   input_58 => add_50, add_51, mul_51, mul_52, rsqrt_18, sub_18, unsqueeze_174, unsqueeze_175, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181
#   input_59 => relu_20
#   x_4 => add_52
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg93_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %arg95_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %arg96_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %convolution_18 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_18]
#   %arg112_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %add_52 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=add_52]
#   %unsqueeze_144 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg93_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_145), kwargs = {})
#   %add_42 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg94_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg95_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_43 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg96_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_43 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %unsqueeze_151), kwargs = {})
#   %unsqueeze_174 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_175), kwargs = {})
#   %add_50 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_177), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_51, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %add_51 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %unsqueeze_181), kwargs = {})
#   %add_52 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_43, %add_51), kwargs = {})
#   %relu_20 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_52,), kwargs = {})
#   return %add_52,%relu_20
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 658944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 208)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp14 = tmp12 - tmp13
    tmp16 = tmp15 + tmp4
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp14 * tmp17
    tmp20 = tmp18 * tmp19
    tmp22 = tmp20 + tmp21
    tmp23 = tmp11 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nh/cnhxsjhay6el663se4tlf53fazssbh6o2olgatec2yathzklcull.py
# Topologically Sorted Source Nodes: [scale_25, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_21 => view_21
#   getitem_20 => unsqueeze_198
#   mul_15 => mul_57
#   scale_25 => mean_5
#   v_10 => view_20
#   y_20 => sum_11
# Graph fragment:
#   %buf76 : Tensor "f32[1, 208, 1, 1][208, 1, 208, 208]cuda:0" = PlaceHolder[target=buf76]
#   %arg126_1 : Tensor "f32[52, 208, 1, 1][208, 1, 1, 1]cuda:0" = PlaceHolder[target=arg126_1]
#   %mean_5 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_22, [-1, -2], True), kwargs = {})
#   %view_20 : Tensor "f32[1, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_5, [1, 208]), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[1, 1, 208][208, 208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_20, 1), kwargs = {})
#   %view_21 : Tensor "f32[52, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg126_1, [52, 208]), kwargs = {})
#   %mul_57 : Tensor "f32[1, 52, 208][10816, 208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_198, %view_21), kwargs = {})
#   %sum_11 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_57, [-1]), kwargs = {})
#   return %sum_11
triton_per_fused_mean_mul_sum_unsqueeze_view_33 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 416, 'r0_': 44096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_33(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 52
    r0_numel = 208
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 208*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 196.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bp/cbpaic5rciurbk464geoe6hxyqrs2s2ctiz4rlgusamvez4rbdpy.py
# Topologically Sorted Source Nodes: [y_21, scale_26, scale_27, v_11, getitem_22, flatten_23, mul_16, y_22], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_23 => view_23
#   getitem_22 => unsqueeze_201
#   mul_16 => mul_58
#   scale_26 => unsqueeze_199, unsqueeze_200
#   scale_27 => relu_23
#   v_11 => view_22
#   y_21 => add_57
#   y_22 => sum_12
# Graph fragment:
#   %sum_11 : Tensor "f32[1, 52][52, 1]cuda:0" = PlaceHolder[target=sum_11]
#   %arg127_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %arg128_1 : Tensor "f32[208, 52, 1, 1][52, 1, 1, 1]cuda:0" = PlaceHolder[target=arg128_1]
#   %add_57 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_11, %arg127_1), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[1, 52, 1][52, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_57, 2), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_199, 3), kwargs = {})
#   %relu_23 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_200,), kwargs = {})
#   %view_22 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_23, [1, 52]), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[1, 1, 52][52, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_22, 1), kwargs = {})
#   %view_23 : Tensor "f32[208, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg128_1, [208, 52]), kwargs = {})
#   %mul_58 : Tensor "f32[1, 208, 52][10816, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_201, %view_23), kwargs = {})
#   %sum_12 : Tensor "f32[1, 208][208, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_58, [-1]), kwargs = {})
#   return %sum_12
triton_per_fused_add_mul_relu_sum_unsqueeze_view_34 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1664, 'r0_': 43680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_34(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 208
    r0_numel = 52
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 52*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e5/ce5wkiexlfdlkck533bniyvavzjzqdgna4wmvdixmg7uvpmrk6m3.py
# Topologically Sorted Source Nodes: [input_68, x_5, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_68 => add_59, add_60, mul_60, mul_61, rsqrt_21, sub_21, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211
#   input_69 => relu_24
#   x_5 => add_61
# Graph fragment:
#   %relu_20 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_20]
#   %convolution_21 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_21]
#   %arg131_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %arg132_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg132_1]
#   %arg133_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg133_1]
#   %arg134_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg134_1]
#   %unsqueeze_204 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %unsqueeze_205), kwargs = {})
#   %add_59 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg132_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_59,), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_207), kwargs = {})
#   %unsqueeze_208 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg133_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %unsqueeze_209), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg134_1, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %add_60 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %unsqueeze_211), kwargs = {})
#   %add_61 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_20, %add_60), kwargs = {})
#   %relu_24 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_61,), kwargs = {})
#   return %relu_24
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 655616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 208)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp5 = tl.full([1], 1e-05, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = libdevice.rsqrt(tmp6)
    tmp8 = tmp3 * tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tmp13 = tmp0 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j7/cj7jbh7vhjs42dnr6tyr4url5wi7wob3m6euhmxs7tbeljl5guyr.py
# Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_113 => add_100, add_101, mul_100, mul_101, rsqrt_35, sub_35, unsqueeze_340, unsqueeze_341, unsqueeze_342, unsqueeze_343, unsqueeze_344, unsqueeze_345, unsqueeze_346, unsqueeze_347
#   input_114 => relu_41
# Graph fragment:
#   %convolution_35 : Tensor "f32[1, 440, 14, 14][86240, 1, 6160, 440]cuda:0" = PlaceHolder[target=convolution_35]
#   %arg217_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %arg220_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg220_1]
#   %unsqueeze_340 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_340, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_341), kwargs = {})
#   %add_100 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg218_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_100,), kwargs = {})
#   %unsqueeze_342 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_342, -1), kwargs = {})
#   %mul_100 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_343), kwargs = {})
#   %unsqueeze_344 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_344, -1), kwargs = {})
#   %mul_101 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_100, %unsqueeze_345), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, -1), kwargs = {})
#   %add_101 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_347), kwargs = {})
#   %relu_41 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_101,), kwargs = {})
#   return %relu_41
triton_poi_fused__native_batch_norm_legit_no_training_relu_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1041920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 86240
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 440)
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


# kernel path: /workspace/work/survey/cache/7j/c7jbc65yex7pthvzyqw4dcsv6qic7gmbau2kubnvjj2bvjanvizg.py
# Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_113 => add_100, add_101, mul_100, mul_101, rsqrt_35, sub_35, unsqueeze_340, unsqueeze_341, unsqueeze_342, unsqueeze_343, unsqueeze_344, unsqueeze_345, unsqueeze_346, unsqueeze_347
#   input_114 => relu_41
#   input_115 => convolution_36
# Graph fragment:
#   %arg221_1 : Tensor "f32[440, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg221_1]
#   %unsqueeze_340 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_340, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_341), kwargs = {})
#   %add_100 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg218_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_100,), kwargs = {})
#   %unsqueeze_342 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_342, -1), kwargs = {})
#   %mul_100 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_343), kwargs = {})
#   %unsqueeze_344 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_344, -1), kwargs = {})
#   %mul_101 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_100, %unsqueeze_345), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, -1), kwargs = {})
#   %add_101 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_347), kwargs = {})
#   %relu_41 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_101,), kwargs = {})
#   %convolution_36 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_41, %arg221_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 55), kwargs = {})
#   return %buf133
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 253440, 'x': 126720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3520
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 8)
    y1 = yindex // 8
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 8*x2 + 72*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bc/cbckyh5uw3coebncznvr5q4bdczz5suh2zty7cz57n52vjgzb4di.py
# Topologically Sorted Source Nodes: [input_116, input_117, scale_50], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_116 => add_102, add_103, mul_102, mul_103, rsqrt_36, sub_36, unsqueeze_348, unsqueeze_349, unsqueeze_350, unsqueeze_351, unsqueeze_352, unsqueeze_353, unsqueeze_354, unsqueeze_355
#   input_117 => relu_42
#   scale_50 => mean_10
# Graph fragment:
#   %convolution_36 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_36]
#   %arg222_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg222_1]
#   %arg223_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %arg224_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg224_1]
#   %arg225_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_42]
#   %unsqueeze_348 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg222_1, -1), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_348, -1), kwargs = {})
#   %sub_36 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_36, %unsqueeze_349), kwargs = {})
#   %add_102 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg223_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_102,), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_351 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_350, -1), kwargs = {})
#   %mul_102 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_351), kwargs = {})
#   %unsqueeze_352 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg224_1, -1), kwargs = {})
#   %unsqueeze_353 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_352, -1), kwargs = {})
#   %mul_103 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_102, %unsqueeze_353), kwargs = {})
#   %unsqueeze_354 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, -1), kwargs = {})
#   %unsqueeze_355 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_354, -1), kwargs = {})
#   %add_103 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_103, %unsqueeze_355), kwargs = {})
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_103,), kwargs = {})
#   %mean_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_42, [-1, -2], True), kwargs = {})
#   return %relu_42,%buf136
triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 269280, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 440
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 440*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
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
    tl.store(in_out_ptr0 + (x0 + 440*r0_1), tmp13, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nb/cnb5qsu267i2ow32ijvjqya5enwulthyq6wdgwk5gfmyl5724xst.py
# Topologically Sorted Source Nodes: [scale_50, v_20, getitem_40, flatten_41, mul_30, y_40], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_41 => view_41
#   getitem_40 => unsqueeze_356
#   mul_30 => mul_104
#   scale_50 => mean_10
#   v_20 => view_40
#   y_40 => sum_21
# Graph fragment:
#   %buf136 : Tensor "f32[1, 440, 1, 1][440, 1, 440, 440]cuda:0" = PlaceHolder[target=buf136]
#   %arg226_1 : Tensor "f32[52, 440, 1, 1][440, 1, 1, 1]cuda:0" = PlaceHolder[target=arg226_1]
#   %mean_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_42, [-1, -2], True), kwargs = {})
#   %view_40 : Tensor "f32[1, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_10, [1, 440]), kwargs = {})
#   %unsqueeze_356 : Tensor "f32[1, 1, 440][440, 440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_40, 1), kwargs = {})
#   %view_41 : Tensor "f32[52, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg226_1, [52, 440]), kwargs = {})
#   %mul_104 : Tensor "f32[1, 52, 440][22880, 440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_356, %view_41), kwargs = {})
#   %sum_21 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_104, [-1]), kwargs = {})
#   return %sum_21
triton_per_fused_mean_mul_sum_unsqueeze_view_39 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_39', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 416, 'r0_': 93280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_39(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 52
    r0_numel = 440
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 440*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/re/cres6gaqtettyddrx2jcaudvbjlgztuvqk4t6ad5icsw62jybgxp.py
# Topologically Sorted Source Nodes: [y_41, scale_51, scale_52, v_21, getitem_42, flatten_43, mul_31, y_42], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_43 => view_43
#   getitem_42 => unsqueeze_359
#   mul_31 => mul_105
#   scale_51 => unsqueeze_357, unsqueeze_358
#   scale_52 => relu_43
#   v_21 => view_42
#   y_41 => add_104
#   y_42 => sum_22
# Graph fragment:
#   %sum_21 : Tensor "f32[1, 52][52, 1]cuda:0" = PlaceHolder[target=sum_21]
#   %arg227_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg227_1]
#   %arg228_1 : Tensor "f32[440, 52, 1, 1][52, 1, 1, 1]cuda:0" = PlaceHolder[target=arg228_1]
#   %add_104 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_21, %arg227_1), kwargs = {})
#   %unsqueeze_357 : Tensor "f32[1, 52, 1][52, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_104, 2), kwargs = {})
#   %unsqueeze_358 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_357, 3), kwargs = {})
#   %relu_43 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_358,), kwargs = {})
#   %view_42 : Tensor "f32[1, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_43, [1, 52]), kwargs = {})
#   %unsqueeze_359 : Tensor "f32[1, 1, 52][52, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_42, 1), kwargs = {})
#   %view_43 : Tensor "f32[440, 52][52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg228_1, [440, 52]), kwargs = {})
#   %mul_105 : Tensor "f32[1, 440, 52][22880, 52, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_359, %view_43), kwargs = {})
#   %sum_22 : Tensor "f32[1, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_105, [-1]), kwargs = {})
#   return %sum_22
triton_per_fused_add_mul_relu_sum_unsqueeze_view_40 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3520, 'r0_': 91936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_40(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 440
    r0_numel = 52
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
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 52*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p6/cp6obvw5ezqeykaz6pqoxucekze5udopznvlqrhsoocqjg47lf6i.py
# Topologically Sorted Source Nodes: [y_43, scale_53, scale_54, input_118], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_118 => mul_106
#   scale_53 => unsqueeze_360, unsqueeze_361
#   scale_54 => sigmoid_10
#   y_43 => add_105
# Graph fragment:
#   %sum_22 : Tensor "f32[1, 440][440, 1]cuda:0" = PlaceHolder[target=sum_22]
#   %arg229_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_42]
#   %add_105 : Tensor "f32[1, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_22, %arg229_1), kwargs = {})
#   %unsqueeze_360 : Tensor "f32[1, 440, 1][440, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_105, 2), kwargs = {})
#   %unsqueeze_361 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_360, 3), kwargs = {})
#   %sigmoid_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_361,), kwargs = {})
#   %mul_106 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_10, %relu_42), kwargs = {})
#   return %mul_106
triton_poi_fused_add_mul_sigmoid_unsqueeze_41 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_unsqueeze_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_unsqueeze_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 262240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_unsqueeze_41(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 21560
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 440)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = tmp3 * tmp4
    tl.store(in_out_ptr0 + (x2), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/53/c534nv4xcz6jsdtxnoebrzgpx2br4lznb566xc3zda62vgwbjcaw.py
# Topologically Sorted Source Nodes: [input_111, input_120, x_10, input_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_111 => add_98, add_99, mul_98, mul_99, rsqrt_34, sub_34, unsqueeze_332, unsqueeze_333, unsqueeze_334, unsqueeze_335, unsqueeze_336, unsqueeze_337, unsqueeze_338, unsqueeze_339
#   input_120 => add_106, add_107, mul_107, mul_108, rsqrt_37, sub_37, unsqueeze_362, unsqueeze_363, unsqueeze_364, unsqueeze_365, unsqueeze_366, unsqueeze_367, unsqueeze_368, unsqueeze_369
#   input_121 => relu_44
#   x_10 => add_108
# Graph fragment:
#   %convolution_34 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_34]
#   %arg212_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %arg213_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %arg214_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg214_1]
#   %arg215_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg215_1]
#   %convolution_37 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_37]
#   %arg231_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %arg232_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %arg233_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg233_1]
#   %arg234_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg234_1]
#   %add_108 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=add_108]
#   %unsqueeze_332 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, -1), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_332, -1), kwargs = {})
#   %sub_34 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_333), kwargs = {})
#   %add_98 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg213_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_98,), kwargs = {})
#   %unsqueeze_334 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, -1), kwargs = {})
#   %mul_98 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %unsqueeze_335), kwargs = {})
#   %unsqueeze_336 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg214_1, -1), kwargs = {})
#   %unsqueeze_337 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_336, -1), kwargs = {})
#   %mul_99 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, %unsqueeze_337), kwargs = {})
#   %unsqueeze_338 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg215_1, -1), kwargs = {})
#   %unsqueeze_339 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_338, -1), kwargs = {})
#   %add_99 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %unsqueeze_339), kwargs = {})
#   %unsqueeze_362 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg231_1, -1), kwargs = {})
#   %unsqueeze_363 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_362, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %unsqueeze_363), kwargs = {})
#   %add_106 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg232_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_106,), kwargs = {})
#   %unsqueeze_364 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_365 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_364, -1), kwargs = {})
#   %mul_107 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_365), kwargs = {})
#   %unsqueeze_366 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg233_1, -1), kwargs = {})
#   %unsqueeze_367 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_366, -1), kwargs = {})
#   %mul_108 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_107, %unsqueeze_367), kwargs = {})
#   %unsqueeze_368 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg234_1, -1), kwargs = {})
#   %unsqueeze_369 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, -1), kwargs = {})
#   %add_107 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_108, %unsqueeze_369), kwargs = {})
#   %add_108 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_99, %add_107), kwargs = {})
#   %relu_44 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_108,), kwargs = {})
#   return %add_108,%relu_44
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_42 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 359040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 21560
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 440)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp14 = tmp12 - tmp13
    tmp16 = tmp15 + tmp4
    tmp17 = libdevice.rsqrt(tmp16)
    tmp18 = tmp14 * tmp17
    tmp20 = tmp18 * tmp19
    tmp22 = tmp20 + tmp21
    tmp23 = tmp11 + tmp22
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ps/cps73vkndcyxi7il3pcqok3ls4qhr6ys7np2l3yw26zkfriyuefy.py
# Topologically Sorted Source Nodes: [input_123, input_124], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_123 => add_109, add_110, mul_109, mul_110, rsqrt_38, sub_38, unsqueeze_370, unsqueeze_371, unsqueeze_372, unsqueeze_373, unsqueeze_374, unsqueeze_375, unsqueeze_376, unsqueeze_377
#   input_124 => relu_45
# Graph fragment:
#   %convolution_38 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_38]
#   %arg236_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %arg237_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %arg238_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %arg239_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %unsqueeze_370 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg236_1, -1), kwargs = {})
#   %unsqueeze_371 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_38, %unsqueeze_371), kwargs = {})
#   %add_109 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg237_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_109,), kwargs = {})
#   %unsqueeze_372 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_373 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_372, -1), kwargs = {})
#   %mul_109 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_373), kwargs = {})
#   %unsqueeze_374 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_375 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_374, -1), kwargs = {})
#   %mul_110 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_109, %unsqueeze_375), kwargs = {})
#   %unsqueeze_376 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_377 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_376, -1), kwargs = {})
#   %add_110 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_110, %unsqueeze_377), kwargs = {})
#   %relu_45 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_110,), kwargs = {})
#   return %relu_45
triton_poi_fused__native_batch_norm_legit_no_training_relu_43 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 265760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_43(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 21560
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 440)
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


# kernel path: /workspace/work/survey/cache/tp/ctpvkhn6j32243c35lsdolgllrlrnypelmhttd4d3ththx3o7xhn.py
# Topologically Sorted Source Nodes: [scale_55, v_22, getitem_44, flatten_45, mul_33, y_44], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_45 => view_45
#   getitem_44 => unsqueeze_386
#   mul_33 => mul_113
#   scale_55 => mean_11
#   v_22 => view_44
#   y_44 => sum_23
# Graph fragment:
#   %buf148 : Tensor "f32[1, 440, 1, 1][440, 1, 440, 440]cuda:0" = PlaceHolder[target=buf148]
#   %arg245_1 : Tensor "f32[110, 440, 1, 1][440, 1, 1, 1]cuda:0" = PlaceHolder[target=arg245_1]
#   %mean_11 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_46, [-1, -2], True), kwargs = {})
#   %view_44 : Tensor "f32[1, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_11, [1, 440]), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[1, 1, 440][440, 440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_44, 1), kwargs = {})
#   %view_45 : Tensor "f32[110, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg245_1, [110, 440]), kwargs = {})
#   %mul_113 : Tensor "f32[1, 110, 440][48400, 440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_386, %view_45), kwargs = {})
#   %sum_23 : Tensor "f32[1, 110][110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_113, [-1]), kwargs = {})
#   return %sum_23
triton_per_fused_mean_mul_sum_unsqueeze_view_44 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 880, 'r0_': 195360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_44(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 110
    r0_numel = 440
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 440*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6e/c6eo56c73ejrym35two3cy2jto57qzlmdlu2rhrs5ykkilk4iq7w.py
# Topologically Sorted Source Nodes: [y_45, scale_56, scale_57, v_23, getitem_46, flatten_47, mul_34, y_46], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_47 => view_47
#   getitem_46 => unsqueeze_389
#   mul_34 => mul_114
#   scale_56 => unsqueeze_387, unsqueeze_388
#   scale_57 => relu_47
#   v_23 => view_46
#   y_45 => add_113
#   y_46 => sum_24
# Graph fragment:
#   %sum_23 : Tensor "f32[1, 110][110, 1]cuda:0" = PlaceHolder[target=sum_23]
#   %arg246_1 : Tensor "f32[110][1]cuda:0" = PlaceHolder[target=arg246_1]
#   %arg247_1 : Tensor "f32[440, 110, 1, 1][110, 1, 1, 1]cuda:0" = PlaceHolder[target=arg247_1]
#   %add_113 : Tensor "f32[1, 110][110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_23, %arg246_1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[1, 110, 1][110, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_113, 2), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[1, 110, 1, 1][110, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_387, 3), kwargs = {})
#   %relu_47 : Tensor "f32[1, 110, 1, 1][110, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_388,), kwargs = {})
#   %view_46 : Tensor "f32[1, 110][110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%relu_47, [1, 110]), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[1, 1, 110][110, 110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_46, 1), kwargs = {})
#   %view_47 : Tensor "f32[440, 110][110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg247_1, [440, 110]), kwargs = {})
#   %mul_114 : Tensor "f32[1, 440, 110][48400, 110, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_389, %view_47), kwargs = {})
#   %sum_24 : Tensor "f32[1, 440][440, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_114, [-1]), kwargs = {})
#   return %sum_24
triton_per_fused_add_mul_relu_sum_unsqueeze_view_45 = async_compile.triton('triton_per_fused_add_mul_relu_sum_unsqueeze_view_45', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_sum_unsqueeze_view_45', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3520, 'r0_': 194480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_sum_unsqueeze_view_45(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 440
    r0_numel = 110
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 110*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ae/cae2klaoczdiktpsmi2ujfghzbmzxiwrz3e7zktjofouode4bvrp.py
# Topologically Sorted Source Nodes: [input_130, x_11, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_130 => add_115, add_116, mul_116, mul_117, rsqrt_40, sub_40, unsqueeze_392, unsqueeze_393, unsqueeze_394, unsqueeze_395, unsqueeze_396, unsqueeze_397, unsqueeze_398, unsqueeze_399
#   input_131 => relu_48
#   x_11 => add_117
# Graph fragment:
#   %relu_44 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_44]
#   %convolution_40 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_40]
#   %arg250_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %arg251_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg251_1]
#   %arg252_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg252_1]
#   %arg253_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg253_1]
#   %unsqueeze_392 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg250_1, -1), kwargs = {})
#   %unsqueeze_393 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_392, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_393), kwargs = {})
#   %add_115 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg251_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_115,), kwargs = {})
#   %unsqueeze_394 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_395 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_394, -1), kwargs = {})
#   %mul_116 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_395), kwargs = {})
#   %unsqueeze_396 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg252_1, -1), kwargs = {})
#   %unsqueeze_397 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_396, -1), kwargs = {})
#   %mul_117 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_116, %unsqueeze_397), kwargs = {})
#   %unsqueeze_398 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg253_1, -1), kwargs = {})
#   %unsqueeze_399 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_398, -1), kwargs = {})
#   %add_116 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_117, %unsqueeze_399), kwargs = {})
#   %add_117 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_44, %add_116), kwargs = {})
#   %relu_48 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_117,), kwargs = {})
#   return %relu_48
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 352000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 21560
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 440)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp5 = tl.full([1], 1e-05, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = libdevice.rsqrt(tmp6)
    tmp8 = tmp3 * tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tmp13 = tmp0 + tmp12
    tmp14 = tl.full([1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nk/cnk2s57auxseghu7rdczgpklx4mdzczs3lvcoketo4dneeyae5ha.py
# Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_170 => add_151, add_152, mul_152, mul_153, rsqrt_52, sub_52, unsqueeze_512, unsqueeze_513, unsqueeze_514, unsqueeze_515, unsqueeze_516, unsqueeze_517, unsqueeze_518, unsqueeze_519
#   input_171 => relu_64
#   x_15 => add_153
#   x_16 => mean_16
# Graph fragment:
#   %relu_60 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_60]
#   %convolution_52 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_52]
#   %arg326_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg327_1]
#   %arg328_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %arg329_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg329_1]
#   %buf197 : Tensor "f32[1, 440, 1, 1][440, 1, 440, 440]cuda:0" = PlaceHolder[target=buf197]
#   %unsqueeze_512 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg326_1, -1), kwargs = {})
#   %unsqueeze_513 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_512, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_52, %unsqueeze_513), kwargs = {})
#   %add_151 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg327_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_151,), kwargs = {})
#   %unsqueeze_514 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_515 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_514, -1), kwargs = {})
#   %mul_152 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_515), kwargs = {})
#   %unsqueeze_516 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg328_1, -1), kwargs = {})
#   %unsqueeze_517 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_516, -1), kwargs = {})
#   %mul_153 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_152, %unsqueeze_517), kwargs = {})
#   %unsqueeze_518 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg329_1, -1), kwargs = {})
#   %unsqueeze_519 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_518, -1), kwargs = {})
#   %add_152 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_153, %unsqueeze_519), kwargs = {})
#   %add_153 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_60, %add_152), kwargs = {})
#   %relu_64 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_153,), kwargs = {})
#   %mean_16 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_64, [-1, -2], True), kwargs = {})
#   return %buf197,%mean_16
triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_47 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_47', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_47', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 183040, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_47(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 440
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
    tmp0 = tl.load(in_ptr0 + (x0 + 440*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 440*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp9 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 - tmp2
    tmp5 = tl.full([1, 1], 1e-05, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = libdevice.rsqrt(tmp6)
    tmp8 = tmp3 * tmp7
    tmp10 = tmp8 * tmp9
    tmp12 = tmp10 + tmp11
    tmp13 = tmp0 + tmp12
    tmp14 = tl.full([1, 1], 0, tl.int32)
    tmp15 = tl.maximum(tmp14, tmp13, tl.PropagateNan.ALL)
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tl.full([1, 1], 49.0, tl.float32)
    tmp21 = (tmp19 / tmp20)
    tl.store(in_out_ptr0 + (x0), tmp21, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1 = args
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
            assert_size_stride(arg0_1, (32, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((32, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 96, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 32, 112, 112), (401408, 1, 3584, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_2.run(buf3, arg2_1, arg3_1, arg4_1, arg5_1, 401408, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (48, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf4 = extern_kernels.convolution(buf3, arg6_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf4, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride(arg11_1, (48, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.convolution]
            buf5 = extern_kernels.convolution(buf3, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf5, (1, 48, 112, 112), (602112, 1, 5376, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf3
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [input_7, input_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_3.run(buf6, arg12_1, arg13_1, arg14_1, arg15_1, 602112, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            assert_size_stride(arg16_1, (48, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf7 = empty_strided_cuda((48, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_4.run(arg16_1, buf7, 384, 9, stream=raw_stream0)
            del arg16_1
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf8 = extern_kernels.convolution(buf6, buf7, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=6, bias=None)
            assert_tensor_metadata(buf8, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf6
            del buf7
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf9 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_5.run(buf9, arg17_1, arg18_1, arg19_1, arg20_1, 150528, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            buf10 = empty_strided_cuda((1, 48, 1, 1, 25), (1200, 1, 1200, 1200, 48), torch.float32)
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_6.run(buf9, buf10, 1200, 126, stream=raw_stream0)
            buf11 = empty_strided_cuda((1, 48, 1, 1), (48, 1, 48, 48), torch.float32)
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_7.run(buf10, buf11, 48, 25, stream=raw_stream0)
            del buf10
            assert_size_stride(arg21_1, (8, 48, 1, 1), (48, 1, 1, 1), 'input')
            buf12 = empty_strided_cuda((1, 8), (8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scale, v, getitem, flatten_1, mul, y], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_8.run(buf11, arg21_1, buf12, 8, 48, stream=raw_stream0)
            del arg21_1
            assert_size_stride_grouped((arg22_1, arg23_1), ((8, ), (48, 8, 1, 1)), ((1, ), (8, 1, 1, 1)), 'input')
            buf13 = reinterpret_tensor(buf11, (1, 48), (48, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [y_1, scale_1, scale_2, v_1, getitem_2, flatten_3, mul_1, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_9.run(buf12, arg22_1, arg23_1, buf13, 48, 8, stream=raw_stream0)
            del arg22_1
            del arg23_1
            del buf12
            assert_size_stride(arg24_1, (48, ), (1, ), 'input')
            buf14 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [y_3, scale_3, scale_4, input_12], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_10.run(buf14, buf13, arg24_1, 150528, stream=raw_stream0)
            del arg24_1
            del buf13
            assert_size_stride(arg25_1, (48, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_3, scale_3, scale_4, input_12, input_13], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf15 = extern_kernels.convolution(buf14, arg25_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf15, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            del buf14
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1, arg26_1, arg27_1, arg28_1, arg29_1), ((48, ), (48, ), (48, ), (48, ), (48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf16 = buf4; del buf4  # reuse
            buf17 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [input_5, input_14, x, input_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_11.run(buf17, arg7_1, arg8_1, arg9_1, arg10_1, buf15, arg26_1, arg27_1, arg28_1, arg29_1, 150528, stream=raw_stream0)
            del arg10_1
            del arg26_1
            del arg27_1
            del arg28_1
            del arg29_1
            del arg7_1
            del arg8_1
            del arg9_1
            del buf15
            assert_size_stride(arg30_1, (104, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, input_16], Original ATen: [aten.relu, aten.convolution]
            buf18 = extern_kernels.convolution(buf17, arg30_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf18, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg30_1
            assert_size_stride(arg35_1, (104, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten.convolution]
            buf19 = extern_kernels.convolution(buf17, arg35_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf19, (1, 104, 56, 56), (326144, 1, 5824, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg35_1
            del buf17
            assert_size_stride_grouped((arg36_1, arg37_1, arg38_1, arg39_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf20, arg36_1, arg37_1, arg38_1, arg39_1, 326144, stream=raw_stream0)
            del arg36_1
            del arg37_1
            del arg38_1
            del arg39_1
            assert_size_stride(arg40_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf21 = empty_strided_cuda((104, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(arg40_1, buf21, 832, 9, stream=raw_stream0)
            del arg40_1
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf22 = extern_kernels.convolution(buf20, buf21, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf22, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf20
            assert_size_stride_grouped((arg41_1, arg42_1, arg43_1, arg44_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf23 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_14.run(buf23, arg41_1, arg42_1, arg43_1, arg44_1, 81536, stream=raw_stream0)
            del arg41_1
            del arg42_1
            del arg43_1
            del arg44_1
            buf24 = empty_strided_cuda((1, 104, 1, 1, 7), (728, 1, 728, 728, 104), torch.float32)
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_15.run(buf23, buf24, 728, 112, stream=raw_stream0)
            buf25 = empty_strided_cuda((1, 104, 1, 1), (104, 1, 104, 104), torch.float32)
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_16.run(buf24, buf25, 104, 7, stream=raw_stream0)
            assert_size_stride(arg45_1, (12, 104, 1, 1), (104, 1, 1, 1), 'input')
            buf26 = empty_strided_cuda((1, 12), (12, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scale_5, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_17.run(buf25, arg45_1, buf26, 12, 104, stream=raw_stream0)
            del arg45_1
            assert_size_stride_grouped((arg46_1, arg47_1), ((12, ), (104, 12, 1, 1)), ((1, ), (12, 1, 1, 1)), 'input')
            buf27 = reinterpret_tensor(buf25, (1, 104), (104, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [y_5, scale_6, scale_7, v_3, getitem_6, flatten_7, mul_4, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_18.run(buf26, arg46_1, arg47_1, buf27, 104, 12, stream=raw_stream0)
            del arg46_1
            del arg47_1
            del buf26
            assert_size_stride(arg48_1, (104, ), (1, ), 'input')
            buf28 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [y_7, scale_8, scale_9, input_24], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_19.run(buf28, buf27, arg48_1, 81536, stream=raw_stream0)
            del arg48_1
            assert_size_stride(arg49_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_7, scale_8, scale_9, input_24, input_25], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg49_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg49_1
            del buf28
            assert_size_stride_grouped((arg31_1, arg32_1, arg33_1, arg34_1, arg50_1, arg51_1, arg52_1, arg53_1), ((104, ), (104, ), (104, ), (104, ), (104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf18; del buf18  # reuse
            buf31 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [input_17, input_26, x_1, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_20.run(buf31, arg31_1, arg32_1, arg33_1, arg34_1, buf29, arg50_1, arg51_1, arg52_1, arg53_1, 81536, stream=raw_stream0)
            del arg31_1
            del arg32_1
            del arg33_1
            del arg34_1
            del arg50_1
            del arg51_1
            del arg52_1
            del arg53_1
            del buf29
            assert_size_stride(arg54_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.relu, aten.convolution]
            buf32 = extern_kernels.convolution(buf31, arg54_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf32, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg54_1
            assert_size_stride_grouped((arg55_1, arg56_1, arg57_1, arg58_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_14.run(buf33, arg55_1, arg56_1, arg57_1, arg58_1, 81536, stream=raw_stream0)
            del arg55_1
            del arg56_1
            del arg57_1
            del arg58_1
            assert_size_stride(arg59_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf34 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30, input_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(arg59_1, buf34, 832, 9, stream=raw_stream0)
            del arg59_1
            # Topologically Sorted Source Nodes: [input_29, input_30, input_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf35 = extern_kernels.convolution(buf33, buf34, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf35, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf33
            assert_size_stride_grouped((arg60_1, arg61_1, arg62_1, arg63_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [input_32, input_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_14.run(buf36, arg60_1, arg61_1, arg62_1, arg63_1, 81536, stream=raw_stream0)
            del arg60_1
            del arg61_1
            del arg62_1
            del arg63_1
            buf37 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_15.run(buf36, buf37, 728, 112, stream=raw_stream0)
            buf38 = reinterpret_tensor(buf27, (1, 104, 1, 1), (104, 1, 104, 104), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_16.run(buf37, buf38, 104, 7, stream=raw_stream0)
            assert_size_stride(arg64_1, (26, 104, 1, 1), (104, 1, 1, 1), 'input')
            buf39 = empty_strided_cuda((1, 26), (26, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scale_10, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_21.run(buf38, arg64_1, buf39, 26, 104, stream=raw_stream0)
            del arg64_1
            assert_size_stride_grouped((arg65_1, arg66_1), ((26, ), (104, 26, 1, 1)), ((1, ), (26, 1, 1, 1)), 'input')
            buf40 = reinterpret_tensor(buf38, (1, 104), (104, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [y_9, scale_11, scale_12, v_5, getitem_10, flatten_11, mul_7, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_22.run(buf39, arg65_1, arg66_1, buf40, 104, 26, stream=raw_stream0)
            del arg65_1
            del arg66_1
            assert_size_stride(arg67_1, (104, ), (1, ), 'input')
            buf41 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [y_11, scale_13, scale_14, input_34], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_19.run(buf41, buf40, arg67_1, 81536, stream=raw_stream0)
            del arg67_1
            assert_size_stride(arg68_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_11, scale_13, scale_14, input_34, input_35], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf42 = extern_kernels.convolution(buf41, arg68_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf42, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg68_1
            del buf41
            assert_size_stride_grouped((arg69_1, arg70_1, arg71_1, arg72_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_36, x_2, input_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23.run(buf43, buf42, arg69_1, arg70_1, arg71_1, arg72_1, 81536, stream=raw_stream0)
            del arg69_1
            del arg70_1
            del arg71_1
            del arg72_1
            del buf42
            assert_size_stride(arg73_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg73_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf44, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg73_1
            assert_size_stride_grouped((arg74_1, arg75_1, arg76_1, arg77_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_14.run(buf45, arg74_1, arg75_1, arg76_1, arg77_1, 81536, stream=raw_stream0)
            del arg74_1
            del arg75_1
            del arg76_1
            del arg77_1
            assert_size_stride(arg78_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf46 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_13.run(arg78_1, buf46, 832, 9, stream=raw_stream0)
            del arg78_1
            # Topologically Sorted Source Nodes: [input_39, input_40, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf47 = extern_kernels.convolution(buf45, buf46, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf47, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf45
            del buf46
            assert_size_stride_grouped((arg79_1, arg80_1, arg81_1, arg82_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_42, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_14.run(buf48, arg79_1, arg80_1, arg81_1, arg82_1, 81536, stream=raw_stream0)
            del arg79_1
            del arg80_1
            del arg81_1
            del arg82_1
            buf49 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [scale_15], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_15.run(buf48, buf49, 728, 112, stream=raw_stream0)
            buf50 = reinterpret_tensor(buf40, (1, 104, 1, 1), (104, 1, 104, 104), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [scale_15], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_16.run(buf49, buf50, 104, 7, stream=raw_stream0)
            del buf49
            assert_size_stride(arg83_1, (26, 104, 1, 1), (104, 1, 1, 1), 'input')
            buf51 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [scale_15, v_6, getitem_12, flatten_13, mul_9, y_12], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_21.run(buf50, arg83_1, buf51, 26, 104, stream=raw_stream0)
            del arg83_1
            assert_size_stride_grouped((arg84_1, arg85_1), ((26, ), (104, 26, 1, 1)), ((1, ), (26, 1, 1, 1)), 'input')
            buf52 = reinterpret_tensor(buf50, (1, 104), (104, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [y_13, scale_16, scale_17, v_7, getitem_14, flatten_15, mul_10, y_14], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_22.run(buf51, arg84_1, arg85_1, buf52, 104, 26, stream=raw_stream0)
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (104, ), (1, ), 'input')
            buf53 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [y_15, scale_18, scale_19, input_44], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_19.run(buf53, buf52, arg86_1, 81536, stream=raw_stream0)
            del arg86_1
            del buf52
            assert_size_stride(arg87_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_15, scale_18, scale_19, input_44, input_45], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf54 = extern_kernels.convolution(buf53, arg87_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf54, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg87_1
            del buf53
            assert_size_stride_grouped((arg88_1, arg89_1, arg90_1, arg91_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf55 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [input_46, x_3, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_23.run(buf55, buf54, arg88_1, arg89_1, arg90_1, arg91_1, 81536, stream=raw_stream0)
            del arg88_1
            del arg89_1
            del arg90_1
            del arg91_1
            del buf54
            assert_size_stride(arg92_1, (208, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48], Original ATen: [aten.convolution]
            buf56 = extern_kernels.convolution(buf55, arg92_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf56, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg92_1
            assert_size_stride(arg97_1, (208, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_50], Original ATen: [aten.convolution]
            buf57 = extern_kernels.convolution(buf55, arg97_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf57, (1, 208, 28, 28), (163072, 1, 5824, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg97_1
            del buf55
            assert_size_stride_grouped((arg98_1, arg99_1, arg100_1, arg101_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf58 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_24.run(buf58, arg98_1, arg99_1, arg100_1, arg101_1, 163072, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg102_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf59 = empty_strided_cuda((208, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg102_1, buf59, 1664, 9, stream=raw_stream0)
            del arg102_1
            # Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf60 = extern_kernels.convolution(buf58, buf59, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf60, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf58
            assert_size_stride_grouped((arg103_1, arg104_1, arg105_1, arg106_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf61 = buf60; del buf60  # reuse
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf61, arg103_1, arg104_1, arg105_1, arg106_1, 40768, stream=raw_stream0)
            del arg103_1
            del arg104_1
            del arg105_1
            del arg106_1
            buf62 = empty_strided_cuda((1, 208, 1, 1, 2), (416, 1, 416, 416, 208), torch.float32)
            # Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf61, buf62, 416, 98, stream=raw_stream0)
            buf63 = empty_strided_cuda((1, 208, 1, 1), (208, 1, 208, 208), torch.float32)
            # Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf62, buf63, 208, 2, stream=raw_stream0)
            assert_size_stride(arg107_1, (26, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf64 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [scale_20, v_8, getitem_16, flatten_17, mul_12, y_16], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_29.run(buf63, arg107_1, buf64, 26, 208, stream=raw_stream0)
            del arg107_1
            assert_size_stride_grouped((arg108_1, arg109_1), ((26, ), (208, 26, 1, 1)), ((1, ), (26, 1, 1, 1)), 'input')
            buf65 = reinterpret_tensor(buf63, (1, 208), (208, 1), 0); del buf63  # reuse
            # Topologically Sorted Source Nodes: [y_17, scale_21, scale_22, v_9, getitem_18, flatten_19, mul_13, y_18], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_30.run(buf64, arg108_1, arg109_1, buf65, 208, 26, stream=raw_stream0)
            del arg108_1
            del arg109_1
            del buf64
            assert_size_stride(arg110_1, (208, ), (1, ), 'input')
            buf66 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [y_19, scale_23, scale_24, input_56], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf66, buf65, arg110_1, 40768, stream=raw_stream0)
            del arg110_1
            assert_size_stride(arg111_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_19, scale_23, scale_24, input_56, input_57], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf67 = extern_kernels.convolution(buf66, arg111_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf67, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg111_1
            del buf66
            assert_size_stride_grouped((arg93_1, arg94_1, arg95_1, arg96_1, arg112_1, arg113_1, arg114_1, arg115_1), ((208, ), (208, ), (208, ), (208, ), (208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf68 = buf56; del buf56  # reuse
            buf69 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_58, x_4, input_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_32.run(buf69, arg93_1, arg94_1, arg95_1, arg96_1, buf67, arg112_1, arg113_1, arg114_1, arg115_1, 40768, stream=raw_stream0)
            del arg112_1
            del arg113_1
            del arg114_1
            del arg115_1
            del arg93_1
            del arg94_1
            del arg95_1
            del arg96_1
            del buf67
            assert_size_stride(arg116_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_59, input_60], Original ATen: [aten.relu, aten.convolution]
            buf70 = extern_kernels.convolution(buf69, arg116_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf70, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg116_1
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1, arg120_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf71, arg117_1, arg118_1, arg119_1, arg120_1, 40768, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            del arg120_1
            assert_size_stride(arg121_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf72 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [input_61, input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg121_1, buf72, 1664, 9, stream=raw_stream0)
            del arg121_1
            # Topologically Sorted Source Nodes: [input_61, input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf73 = extern_kernels.convolution(buf71, buf72, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf73, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf71
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1, arg125_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf74 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [input_64, input_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf74, arg122_1, arg123_1, arg124_1, arg125_1, 40768, stream=raw_stream0)
            del arg122_1
            del arg123_1
            del arg124_1
            del arg125_1
            buf75 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [scale_25], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf74, buf75, 416, 98, stream=raw_stream0)
            buf76 = reinterpret_tensor(buf65, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [scale_25], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf75, buf76, 208, 2, stream=raw_stream0)
            assert_size_stride(arg126_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf77 = empty_strided_cuda((1, 52), (52, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scale_25, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_33.run(buf76, arg126_1, buf77, 52, 208, stream=raw_stream0)
            del arg126_1
            assert_size_stride_grouped((arg127_1, arg128_1), ((52, ), (208, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf78 = reinterpret_tensor(buf76, (1, 208), (208, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [y_21, scale_26, scale_27, v_11, getitem_22, flatten_23, mul_16, y_22], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_34.run(buf77, arg127_1, arg128_1, buf78, 208, 52, stream=raw_stream0)
            del arg127_1
            del arg128_1
            assert_size_stride(arg129_1, (208, ), (1, ), 'input')
            buf79 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [y_23, scale_28, scale_29, input_66], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf79, buf78, arg129_1, 40768, stream=raw_stream0)
            del arg129_1
            assert_size_stride(arg130_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_23, scale_28, scale_29, input_66, input_67], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf80 = extern_kernels.convolution(buf79, arg130_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf80, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg130_1
            del buf79
            assert_size_stride_grouped((arg131_1, arg132_1, arg133_1, arg134_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf81 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [input_68, x_5, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35.run(buf81, buf80, arg131_1, arg132_1, arg133_1, arg134_1, 40768, stream=raw_stream0)
            del arg131_1
            del arg132_1
            del arg133_1
            del arg134_1
            del buf80
            assert_size_stride(arg135_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_70], Original ATen: [aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg135_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf82, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg135_1
            assert_size_stride_grouped((arg136_1, arg137_1, arg138_1, arg139_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf83, arg136_1, arg137_1, arg138_1, arg139_1, 40768, stream=raw_stream0)
            del arg136_1
            del arg137_1
            del arg138_1
            del arg139_1
            assert_size_stride(arg140_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf84 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg140_1, buf84, 1664, 9, stream=raw_stream0)
            del arg140_1
            # Topologically Sorted Source Nodes: [input_71, input_72, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf85 = extern_kernels.convolution(buf83, buf84, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf85, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf83
            assert_size_stride_grouped((arg141_1, arg142_1, arg143_1, arg144_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf86 = buf85; del buf85  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf86, arg141_1, arg142_1, arg143_1, arg144_1, 40768, stream=raw_stream0)
            del arg141_1
            del arg142_1
            del arg143_1
            del arg144_1
            buf87 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [scale_30], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf86, buf87, 416, 98, stream=raw_stream0)
            buf88 = reinterpret_tensor(buf78, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [scale_30], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf87, buf88, 208, 2, stream=raw_stream0)
            assert_size_stride(arg145_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf89 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [scale_30, v_12, getitem_24, flatten_25, mul_18, y_24], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_33.run(buf88, arg145_1, buf89, 52, 208, stream=raw_stream0)
            del arg145_1
            assert_size_stride_grouped((arg146_1, arg147_1), ((52, ), (208, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf90 = reinterpret_tensor(buf88, (1, 208), (208, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [y_25, scale_31, scale_32, v_13, getitem_26, flatten_27, mul_19, y_26], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_34.run(buf89, arg146_1, arg147_1, buf90, 208, 52, stream=raw_stream0)
            del arg146_1
            del arg147_1
            assert_size_stride(arg148_1, (208, ), (1, ), 'input')
            buf91 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [y_27, scale_33, scale_34, input_76], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf91, buf90, arg148_1, 40768, stream=raw_stream0)
            del arg148_1
            assert_size_stride(arg149_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_27, scale_33, scale_34, input_76, input_77], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf92 = extern_kernels.convolution(buf91, arg149_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf92, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg149_1
            del buf91
            assert_size_stride_grouped((arg150_1, arg151_1, arg152_1, arg153_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf93 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_78, x_6, input_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35.run(buf93, buf92, arg150_1, arg151_1, arg152_1, arg153_1, 40768, stream=raw_stream0)
            del arg150_1
            del arg151_1
            del arg152_1
            del arg153_1
            del buf92
            assert_size_stride(arg154_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_80], Original ATen: [aten.convolution]
            buf94 = extern_kernels.convolution(buf93, arg154_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf94, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg154_1
            assert_size_stride_grouped((arg155_1, arg156_1, arg157_1, arg158_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf95 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf95, arg155_1, arg156_1, arg157_1, arg158_1, 40768, stream=raw_stream0)
            del arg155_1
            del arg156_1
            del arg157_1
            del arg158_1
            assert_size_stride(arg159_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf96 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg159_1, buf96, 1664, 9, stream=raw_stream0)
            del arg159_1
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf97 = extern_kernels.convolution(buf95, buf96, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf97, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf95
            assert_size_stride_grouped((arg160_1, arg161_1, arg162_1, arg163_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf98 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [input_84, input_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf98, arg160_1, arg161_1, arg162_1, arg163_1, 40768, stream=raw_stream0)
            del arg160_1
            del arg161_1
            del arg162_1
            del arg163_1
            buf99 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [scale_35], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf98, buf99, 416, 98, stream=raw_stream0)
            buf100 = reinterpret_tensor(buf90, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [scale_35], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf99, buf100, 208, 2, stream=raw_stream0)
            assert_size_stride(arg164_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf101 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [scale_35, v_14, getitem_28, flatten_29, mul_21, y_28], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_33.run(buf100, arg164_1, buf101, 52, 208, stream=raw_stream0)
            del arg164_1
            assert_size_stride_grouped((arg165_1, arg166_1), ((52, ), (208, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf102 = reinterpret_tensor(buf100, (1, 208), (208, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [y_29, scale_36, scale_37, v_15, getitem_30, flatten_31, mul_22, y_30], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_34.run(buf101, arg165_1, arg166_1, buf102, 208, 52, stream=raw_stream0)
            del arg165_1
            del arg166_1
            assert_size_stride(arg167_1, (208, ), (1, ), 'input')
            buf103 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [y_31, scale_38, scale_39, input_86], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf103, buf102, arg167_1, 40768, stream=raw_stream0)
            del arg167_1
            assert_size_stride(arg168_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_31, scale_38, scale_39, input_86, input_87], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf104 = extern_kernels.convolution(buf103, arg168_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf104, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg168_1
            del buf103
            assert_size_stride_grouped((arg169_1, arg170_1, arg171_1, arg172_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf105 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [input_88, x_7, input_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35.run(buf105, buf104, arg169_1, arg170_1, arg171_1, arg172_1, 40768, stream=raw_stream0)
            del arg169_1
            del arg170_1
            del arg171_1
            del arg172_1
            del buf104
            assert_size_stride(arg173_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_90], Original ATen: [aten.convolution]
            buf106 = extern_kernels.convolution(buf105, arg173_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf106, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg173_1
            assert_size_stride_grouped((arg174_1, arg175_1, arg176_1, arg177_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf107 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf107, arg174_1, arg175_1, arg176_1, arg177_1, 40768, stream=raw_stream0)
            del arg174_1
            del arg175_1
            del arg176_1
            del arg177_1
            assert_size_stride(arg178_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf108 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg178_1, buf108, 1664, 9, stream=raw_stream0)
            del arg178_1
            # Topologically Sorted Source Nodes: [input_91, input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf109 = extern_kernels.convolution(buf107, buf108, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf109, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf107
            assert_size_stride_grouped((arg179_1, arg180_1, arg181_1, arg182_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf110 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [input_94, input_95], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf110, arg179_1, arg180_1, arg181_1, arg182_1, 40768, stream=raw_stream0)
            del arg179_1
            del arg180_1
            del arg181_1
            del arg182_1
            buf111 = buf99; del buf99  # reuse
            # Topologically Sorted Source Nodes: [scale_40], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf110, buf111, 416, 98, stream=raw_stream0)
            buf112 = reinterpret_tensor(buf102, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [scale_40], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf111, buf112, 208, 2, stream=raw_stream0)
            assert_size_stride(arg183_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf113 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [scale_40, v_16, getitem_32, flatten_33, mul_24, y_32], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_33.run(buf112, arg183_1, buf113, 52, 208, stream=raw_stream0)
            del arg183_1
            assert_size_stride_grouped((arg184_1, arg185_1), ((52, ), (208, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf114 = reinterpret_tensor(buf112, (1, 208), (208, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [y_33, scale_41, scale_42, v_17, getitem_34, flatten_35, mul_25, y_34], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_34.run(buf113, arg184_1, arg185_1, buf114, 208, 52, stream=raw_stream0)
            del arg184_1
            del arg185_1
            assert_size_stride(arg186_1, (208, ), (1, ), 'input')
            buf115 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [y_35, scale_43, scale_44, input_96], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf115, buf114, arg186_1, 40768, stream=raw_stream0)
            del arg186_1
            assert_size_stride(arg187_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_35, scale_43, scale_44, input_96, input_97], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf116 = extern_kernels.convolution(buf115, arg187_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf116, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg187_1
            del buf115
            assert_size_stride_grouped((arg188_1, arg189_1, arg190_1, arg191_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf117 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_98, x_8, input_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35.run(buf117, buf116, arg188_1, arg189_1, arg190_1, arg191_1, 40768, stream=raw_stream0)
            del arg188_1
            del arg189_1
            del arg190_1
            del arg191_1
            del buf116
            assert_size_stride(arg192_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_100], Original ATen: [aten.convolution]
            buf118 = extern_kernels.convolution(buf117, arg192_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf118, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg192_1
            assert_size_stride_grouped((arg193_1, arg194_1, arg195_1, arg196_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf119 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_102], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf119, arg193_1, arg194_1, arg195_1, arg196_1, 40768, stream=raw_stream0)
            del arg193_1
            del arg194_1
            del arg195_1
            del arg196_1
            assert_size_stride(arg197_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf120 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_102, input_103], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_25.run(arg197_1, buf120, 1664, 9, stream=raw_stream0)
            del arg197_1
            # Topologically Sorted Source Nodes: [input_101, input_102, input_103], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf121 = extern_kernels.convolution(buf119, buf120, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf121, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf119
            del buf120
            assert_size_stride_grouped((arg198_1, arg199_1, arg200_1, arg201_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf122 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_26.run(buf122, arg198_1, arg199_1, arg200_1, arg201_1, 40768, stream=raw_stream0)
            del arg198_1
            del arg199_1
            del arg200_1
            del arg201_1
            buf123 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [scale_45], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_27.run(buf122, buf123, 416, 98, stream=raw_stream0)
            buf124 = reinterpret_tensor(buf114, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [scale_45], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_28.run(buf123, buf124, 208, 2, stream=raw_stream0)
            del buf123
            assert_size_stride(arg202_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            buf125 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [scale_45, v_18, getitem_36, flatten_37, mul_27, y_36], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_33.run(buf124, arg202_1, buf125, 52, 208, stream=raw_stream0)
            del arg202_1
            assert_size_stride_grouped((arg203_1, arg204_1), ((52, ), (208, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf126 = reinterpret_tensor(buf124, (1, 208), (208, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [y_37, scale_46, scale_47, v_19, getitem_38, flatten_39, mul_28, y_38], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_34.run(buf125, arg203_1, arg204_1, buf126, 208, 52, stream=raw_stream0)
            del arg203_1
            del arg204_1
            assert_size_stride(arg205_1, (208, ), (1, ), 'input')
            buf127 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [y_39, scale_48, scale_49, input_106], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_31.run(buf127, buf126, arg205_1, 40768, stream=raw_stream0)
            del arg205_1
            del buf126
            assert_size_stride(arg206_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_39, scale_48, scale_49, input_106, input_107], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg206_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf128, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg206_1
            del buf127
            assert_size_stride_grouped((arg207_1, arg208_1, arg209_1, arg210_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf129 = buf117; del buf117  # reuse
            # Topologically Sorted Source Nodes: [input_108, x_9, input_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_35.run(buf129, buf128, arg207_1, arg208_1, arg209_1, arg210_1, 40768, stream=raw_stream0)
            del arg207_1
            del arg208_1
            del arg209_1
            del arg210_1
            del buf128
            assert_size_stride(arg211_1, (440, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten.convolution]
            buf130 = extern_kernels.convolution(buf129, arg211_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf130, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg211_1
            assert_size_stride(arg216_1, (440, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_112], Original ATen: [aten.convolution]
            buf131 = extern_kernels.convolution(buf129, arg216_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf131, (1, 440, 14, 14), (86240, 1, 6160, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg216_1
            del buf129
            assert_size_stride_grouped((arg217_1, arg218_1, arg219_1, arg220_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_36.run(buf132, arg217_1, arg218_1, arg219_1, arg220_1, 86240, stream=raw_stream0)
            del arg217_1
            del arg218_1
            del arg219_1
            del arg220_1
            assert_size_stride(arg221_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf133 = empty_strided_cuda((440, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg221_1, buf133, 3520, 9, stream=raw_stream0)
            del arg221_1
            # Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf134 = extern_kernels.convolution(buf132, buf133, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf134, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf132
            assert_size_stride_grouped((arg222_1, arg223_1, arg224_1, arg225_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf135 = buf134; del buf134  # reuse
            buf136 = empty_strided_cuda((1, 440, 1, 1), (440, 1, 440, 440), torch.float32)
            # Topologically Sorted Source Nodes: [input_116, input_117, scale_50], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf135, arg222_1, arg223_1, arg224_1, arg225_1, buf136, 440, 49, stream=raw_stream0)
            del arg222_1
            del arg223_1
            del arg224_1
            del arg225_1
            assert_size_stride(arg226_1, (52, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf137 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [scale_50, v_20, getitem_40, flatten_41, mul_30, y_40], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_39.run(buf136, arg226_1, buf137, 52, 440, stream=raw_stream0)
            del arg226_1
            assert_size_stride_grouped((arg227_1, arg228_1), ((52, ), (440, 52, 1, 1)), ((1, ), (52, 1, 1, 1)), 'input')
            buf138 = reinterpret_tensor(buf136, (1, 440), (440, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [y_41, scale_51, scale_52, v_21, getitem_42, flatten_43, mul_31, y_42], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_40.run(buf137, arg227_1, arg228_1, buf138, 440, 52, stream=raw_stream0)
            del arg227_1
            del arg228_1
            del buf137
            assert_size_stride(arg229_1, (440, ), (1, ), 'input')
            buf139 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [y_43, scale_53, scale_54, input_118], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf139, buf138, arg229_1, 21560, stream=raw_stream0)
            del arg229_1
            assert_size_stride(arg230_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_43, scale_53, scale_54, input_118, input_119], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf140 = extern_kernels.convolution(buf139, arg230_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf140, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg230_1
            del buf139
            assert_size_stride_grouped((arg212_1, arg213_1, arg214_1, arg215_1, arg231_1, arg232_1, arg233_1, arg234_1), ((440, ), (440, ), (440, ), (440, ), (440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf141 = buf130; del buf130  # reuse
            buf142 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [input_111, input_120, x_10, input_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_42.run(buf142, arg212_1, arg213_1, arg214_1, arg215_1, buf140, arg231_1, arg232_1, arg233_1, arg234_1, 21560, stream=raw_stream0)
            del arg212_1
            del arg213_1
            del arg214_1
            del arg215_1
            del arg231_1
            del arg232_1
            del arg233_1
            del arg234_1
            del buf140
            assert_size_stride(arg235_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_121, input_122], Original ATen: [aten.relu, aten.convolution]
            buf143 = extern_kernels.convolution(buf142, arg235_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf143, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg235_1
            assert_size_stride_grouped((arg236_1, arg237_1, arg238_1, arg239_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf144 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [input_123, input_124], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_43.run(buf144, arg236_1, arg237_1, arg238_1, arg239_1, 21560, stream=raw_stream0)
            del arg236_1
            del arg237_1
            del arg238_1
            del arg239_1
            assert_size_stride(arg240_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf145 = buf133; del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_123, input_124, input_125], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg240_1, buf145, 3520, 9, stream=raw_stream0)
            del arg240_1
            # Topologically Sorted Source Nodes: [input_123, input_124, input_125], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf146 = extern_kernels.convolution(buf144, buf145, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf146, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf144
            assert_size_stride_grouped((arg241_1, arg242_1, arg243_1, arg244_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf147 = buf146; del buf146  # reuse
            buf148 = reinterpret_tensor(buf138, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [input_126, input_127, scale_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf147, arg241_1, arg242_1, arg243_1, arg244_1, buf148, 440, 49, stream=raw_stream0)
            del arg241_1
            del arg242_1
            del arg243_1
            del arg244_1
            assert_size_stride(arg245_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf149 = empty_strided_cuda((1, 110), (110, 1), torch.float32)
            # Topologically Sorted Source Nodes: [scale_55, v_22, getitem_44, flatten_45, mul_33, y_44], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_44.run(buf148, arg245_1, buf149, 110, 440, stream=raw_stream0)
            del arg245_1
            assert_size_stride_grouped((arg246_1, arg247_1), ((110, ), (440, 110, 1, 1)), ((1, ), (110, 1, 1, 1)), 'input')
            buf150 = reinterpret_tensor(buf148, (1, 440), (440, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [y_45, scale_56, scale_57, v_23, getitem_46, flatten_47, mul_34, y_46], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_45.run(buf149, arg246_1, arg247_1, buf150, 440, 110, stream=raw_stream0)
            del arg246_1
            del arg247_1
            assert_size_stride(arg248_1, (440, ), (1, ), 'input')
            buf151 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [y_47, scale_58, scale_59, input_128], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf151, buf150, arg248_1, 21560, stream=raw_stream0)
            del arg248_1
            assert_size_stride(arg249_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_47, scale_58, scale_59, input_128, input_129], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf152 = extern_kernels.convolution(buf151, arg249_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf152, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg249_1
            del buf151
            assert_size_stride_grouped((arg250_1, arg251_1, arg252_1, arg253_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf153 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [input_130, x_11, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46.run(buf153, buf152, arg250_1, arg251_1, arg252_1, arg253_1, 21560, stream=raw_stream0)
            del arg250_1
            del arg251_1
            del arg252_1
            del arg253_1
            del buf152
            assert_size_stride(arg254_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132], Original ATen: [aten.convolution]
            buf154 = extern_kernels.convolution(buf153, arg254_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf154, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg254_1
            assert_size_stride_grouped((arg255_1, arg256_1, arg257_1, arg258_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf155 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [input_133, input_134], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_43.run(buf155, arg255_1, arg256_1, arg257_1, arg258_1, 21560, stream=raw_stream0)
            del arg255_1
            del arg256_1
            del arg257_1
            del arg258_1
            assert_size_stride(arg259_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf156 = buf145; del buf145  # reuse
            # Topologically Sorted Source Nodes: [input_133, input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg259_1, buf156, 3520, 9, stream=raw_stream0)
            del arg259_1
            # Topologically Sorted Source Nodes: [input_133, input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf157 = extern_kernels.convolution(buf155, buf156, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf157, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf155
            assert_size_stride_grouped((arg260_1, arg261_1, arg262_1, arg263_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf158 = buf157; del buf157  # reuse
            buf159 = reinterpret_tensor(buf150, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [input_136, input_137, scale_60], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf158, arg260_1, arg261_1, arg262_1, arg263_1, buf159, 440, 49, stream=raw_stream0)
            del arg260_1
            del arg261_1
            del arg262_1
            del arg263_1
            assert_size_stride(arg264_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf160 = buf149; del buf149  # reuse
            # Topologically Sorted Source Nodes: [scale_60, v_24, getitem_48, flatten_49, mul_36, y_48], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_44.run(buf159, arg264_1, buf160, 110, 440, stream=raw_stream0)
            del arg264_1
            assert_size_stride_grouped((arg265_1, arg266_1), ((110, ), (440, 110, 1, 1)), ((1, ), (110, 1, 1, 1)), 'input')
            buf161 = reinterpret_tensor(buf159, (1, 440), (440, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [y_49, scale_61, scale_62, v_25, getitem_50, flatten_51, mul_37, y_50], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_45.run(buf160, arg265_1, arg266_1, buf161, 440, 110, stream=raw_stream0)
            del arg265_1
            del arg266_1
            assert_size_stride(arg267_1, (440, ), (1, ), 'input')
            buf162 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [y_51, scale_63, scale_64, input_138], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf162, buf161, arg267_1, 21560, stream=raw_stream0)
            del arg267_1
            assert_size_stride(arg268_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_51, scale_63, scale_64, input_138, input_139], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf163 = extern_kernels.convolution(buf162, arg268_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf163, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg268_1
            del buf162
            assert_size_stride_grouped((arg269_1, arg270_1, arg271_1, arg272_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf164 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [input_140, x_12, input_141], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46.run(buf164, buf163, arg269_1, arg270_1, arg271_1, arg272_1, 21560, stream=raw_stream0)
            del arg269_1
            del arg270_1
            del arg271_1
            del arg272_1
            del buf163
            assert_size_stride(arg273_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_142], Original ATen: [aten.convolution]
            buf165 = extern_kernels.convolution(buf164, arg273_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf165, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg273_1
            assert_size_stride_grouped((arg274_1, arg275_1, arg276_1, arg277_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf166 = buf165; del buf165  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_43.run(buf166, arg274_1, arg275_1, arg276_1, arg277_1, 21560, stream=raw_stream0)
            del arg274_1
            del arg275_1
            del arg276_1
            del arg277_1
            assert_size_stride(arg278_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf167 = buf156; del buf156  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144, input_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg278_1, buf167, 3520, 9, stream=raw_stream0)
            del arg278_1
            # Topologically Sorted Source Nodes: [input_143, input_144, input_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf168 = extern_kernels.convolution(buf166, buf167, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf168, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf166
            assert_size_stride_grouped((arg279_1, arg280_1, arg281_1, arg282_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf169 = buf168; del buf168  # reuse
            buf170 = reinterpret_tensor(buf161, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147, scale_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf169, arg279_1, arg280_1, arg281_1, arg282_1, buf170, 440, 49, stream=raw_stream0)
            del arg279_1
            del arg280_1
            del arg281_1
            del arg282_1
            assert_size_stride(arg283_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf171 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [scale_65, v_26, getitem_52, flatten_53, mul_39, y_52], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_44.run(buf170, arg283_1, buf171, 110, 440, stream=raw_stream0)
            del arg283_1
            assert_size_stride_grouped((arg284_1, arg285_1), ((110, ), (440, 110, 1, 1)), ((1, ), (110, 1, 1, 1)), 'input')
            buf172 = reinterpret_tensor(buf170, (1, 440), (440, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [y_53, scale_66, scale_67, v_27, getitem_54, flatten_55, mul_40, y_54], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_45.run(buf171, arg284_1, arg285_1, buf172, 440, 110, stream=raw_stream0)
            del arg284_1
            del arg285_1
            assert_size_stride(arg286_1, (440, ), (1, ), 'input')
            buf173 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [y_55, scale_68, scale_69, input_148], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf173, buf172, arg286_1, 21560, stream=raw_stream0)
            del arg286_1
            assert_size_stride(arg287_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_55, scale_68, scale_69, input_148, input_149], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf174 = extern_kernels.convolution(buf173, arg287_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf174, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg287_1
            del buf173
            assert_size_stride_grouped((arg288_1, arg289_1, arg290_1, arg291_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf175 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_150, x_13, input_151], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46.run(buf175, buf174, arg288_1, arg289_1, arg290_1, arg291_1, 21560, stream=raw_stream0)
            del arg288_1
            del arg289_1
            del arg290_1
            del arg291_1
            del buf174
            assert_size_stride(arg292_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_152], Original ATen: [aten.convolution]
            buf176 = extern_kernels.convolution(buf175, arg292_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf176, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg292_1
            assert_size_stride_grouped((arg293_1, arg294_1, arg295_1, arg296_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf177 = buf176; del buf176  # reuse
            # Topologically Sorted Source Nodes: [input_153, input_154], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_43.run(buf177, arg293_1, arg294_1, arg295_1, arg296_1, 21560, stream=raw_stream0)
            del arg293_1
            del arg294_1
            del arg295_1
            del arg296_1
            assert_size_stride(arg297_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf178 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [input_153, input_154, input_155], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg297_1, buf178, 3520, 9, stream=raw_stream0)
            del arg297_1
            # Topologically Sorted Source Nodes: [input_153, input_154, input_155], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf179 = extern_kernels.convolution(buf177, buf178, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf179, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf177
            assert_size_stride_grouped((arg298_1, arg299_1, arg300_1, arg301_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf180 = buf179; del buf179  # reuse
            buf181 = reinterpret_tensor(buf172, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [input_156, input_157, scale_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf180, arg298_1, arg299_1, arg300_1, arg301_1, buf181, 440, 49, stream=raw_stream0)
            del arg298_1
            del arg299_1
            del arg300_1
            del arg301_1
            assert_size_stride(arg302_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf182 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [scale_70, v_28, getitem_56, flatten_57, mul_42, y_56], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_44.run(buf181, arg302_1, buf182, 110, 440, stream=raw_stream0)
            del arg302_1
            assert_size_stride_grouped((arg303_1, arg304_1), ((110, ), (440, 110, 1, 1)), ((1, ), (110, 1, 1, 1)), 'input')
            buf183 = reinterpret_tensor(buf181, (1, 440), (440, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [y_57, scale_71, scale_72, v_29, getitem_58, flatten_59, mul_43, y_58], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_45.run(buf182, arg303_1, arg304_1, buf183, 440, 110, stream=raw_stream0)
            del arg303_1
            del arg304_1
            assert_size_stride(arg305_1, (440, ), (1, ), 'input')
            buf184 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [y_59, scale_73, scale_74, input_158], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf184, buf183, arg305_1, 21560, stream=raw_stream0)
            del arg305_1
            assert_size_stride(arg306_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_59, scale_73, scale_74, input_158, input_159], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf185 = extern_kernels.convolution(buf184, arg306_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf185, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg306_1
            del buf184
            assert_size_stride_grouped((arg307_1, arg308_1, arg309_1, arg310_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf186 = buf175; del buf175  # reuse
            # Topologically Sorted Source Nodes: [input_160, x_14, input_161], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_46.run(buf186, buf185, arg307_1, arg308_1, arg309_1, arg310_1, 21560, stream=raw_stream0)
            del arg307_1
            del arg308_1
            del arg309_1
            del arg310_1
            del buf185
            assert_size_stride(arg311_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_162], Original ATen: [aten.convolution]
            buf187 = extern_kernels.convolution(buf186, arg311_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf187, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg311_1
            assert_size_stride_grouped((arg312_1, arg313_1, arg314_1, arg315_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf188 = buf187; del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_163, input_164], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_43.run(buf188, arg312_1, arg313_1, arg314_1, arg315_1, 21560, stream=raw_stream0)
            del arg312_1
            del arg313_1
            del arg314_1
            del arg315_1
            assert_size_stride(arg316_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf189 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [input_163, input_164, input_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_37.run(arg316_1, buf189, 3520, 9, stream=raw_stream0)
            del arg316_1
            # Topologically Sorted Source Nodes: [input_163, input_164, input_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf190 = extern_kernels.convolution(buf188, buf189, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf190, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf188
            del buf189
            assert_size_stride_grouped((arg317_1, arg318_1, arg319_1, arg320_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf191 = buf190; del buf190  # reuse
            buf192 = reinterpret_tensor(buf183, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [input_166, input_167, scale_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_38.run(buf191, arg317_1, arg318_1, arg319_1, arg320_1, buf192, 440, 49, stream=raw_stream0)
            del arg317_1
            del arg318_1
            del arg319_1
            del arg320_1
            assert_size_stride(arg321_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            buf193 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [scale_75, v_30, getitem_60, flatten_61, mul_45, y_60], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_44.run(buf192, arg321_1, buf193, 110, 440, stream=raw_stream0)
            del arg321_1
            assert_size_stride_grouped((arg322_1, arg323_1), ((110, ), (440, 110, 1, 1)), ((1, ), (110, 1, 1, 1)), 'input')
            buf194 = reinterpret_tensor(buf192, (1, 440), (440, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [y_61, scale_76, scale_77, v_31, getitem_62, flatten_63, mul_46, y_62], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_sum_unsqueeze_view_45.run(buf193, arg322_1, arg323_1, buf194, 440, 110, stream=raw_stream0)
            del arg322_1
            del arg323_1
            del buf193
            assert_size_stride(arg324_1, (440, ), (1, ), 'input')
            buf195 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [y_63, scale_78, scale_79, input_168], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_unsqueeze_41.run(buf195, buf194, arg324_1, 21560, stream=raw_stream0)
            del arg324_1
            assert_size_stride(arg325_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_63, scale_78, scale_79, input_168, input_169], Original ATen: [aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf196 = extern_kernels.convolution(buf195, arg325_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf196, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg325_1
            del buf195
            assert_size_stride_grouped((arg326_1, arg327_1, arg328_1, arg329_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf197 = reinterpret_tensor(buf194, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf194  # reuse
            buf198 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_47.run(buf198, buf186, buf196, arg326_1, arg327_1, arg328_1, arg329_1, 440, 49, stream=raw_stream0)
            del arg326_1
            del arg327_1
            del arg328_1
            del arg329_1
            del buf186
            del buf196
            assert_size_stride_grouped((arg331_1, arg330_1), ((1000, ), (1000, 440)), ((1, ), (440, 1)), 'input')
            buf199 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16, x_17, x_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg331_1, reinterpret_tensor(buf198, (1, 440), (0, 1), 0), reinterpret_tensor(arg330_1, (440, 1000), (1, 440), 0), alpha=1, beta=1, out=buf199)
            del arg330_1
            del arg331_1
            del buf198
        return (buf199, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((48, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((48, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((48, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((8, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((48, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((48, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((104, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((104, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((104, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((12, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((104, 12, 1, 1), (12, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((104, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((104, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((104, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((26, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((26, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((104, 26, 1, 1), (26, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((104, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((104, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((104, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((26, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((26, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((104, 26, 1, 1), (26, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((104, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((104, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((208, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((208, 104, 1, 1), (104, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((26, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((26, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((208, 26, 1, 1), (26, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((52, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((208, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((52, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((208, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((52, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((208, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((52, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((208, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((208, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((52, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((208, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((208, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((208, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((440, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((440, 208, 1, 1), (208, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((52, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((440, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((110, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((110, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((440, 110, 1, 1), (110, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((110, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((110, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((440, 110, 1, 1), (110, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((110, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((110, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((440, 110, 1, 1), (110, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((110, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((110, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((440, 110, 1, 1), (110, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((440, 8, 3, 3), (72, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((110, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((110, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((440, 110, 1, 1), (110, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((440, 440, 1, 1), (440, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((440, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((1000, 440), (440, 1), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

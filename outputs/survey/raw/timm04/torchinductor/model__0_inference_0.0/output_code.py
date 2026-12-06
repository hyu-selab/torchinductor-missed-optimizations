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


# kernel path: /workspace/work/survey/cache/ou/couzgscqy6wqjzwggmu6ri4bzfkd3tzz3qxbfaqq2g65albt5i5n.py
# Topologically Sorted Source Nodes: [input_2, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   x => add_2, erf, mul_2, mul_3, mul_4
# Graph fragment:
#   %convolution : Tensor "f32[1, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_1 : Tensor "f32[1, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=add_1]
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
#   %add_1 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %mul_2 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %mul_3 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_3,), kwargs = {})
#   %add_2 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %add_2), kwargs = {})
#   return %add_1,%mul_4
triton_poi_fused__native_batch_norm_legit_no_training_gelu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2z/c2zx5utsjnqovimltxb4mczey4vlfax6scgmqldgc4cooadb6k2q.py
# Topologically Sorted Source Nodes: [x, input_3], Original ATen: [aten.gelu, aten.convolution]
# Source node to ATen node mapping:
#   input_3 => convolution_1
#   x => add_2, erf, mul_2, mul_3, mul_4
# Graph fragment:
#   %arg6_1 : Tensor "f32[64, 32, 3, 3][288, 9, 3, 1]cuda:0" = PlaceHolder[target=arg6_1]
#   %mul_2 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %mul_3 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_3,), kwargs = {})
#   %add_2 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %add_2), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_4, %arg6_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf5
triton_poi_fused_convolution_gelu_3 = async_compile.triton('triton_poi_fused_convolution_gelu_3', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 147456, 'x': 73728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_3(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2048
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


# kernel path: /workspace/work/survey/cache/6b/c6bx4siuv7h6iegkoxh2dxqeel5qjf4t7xdicr7y55c6y5cer774.py
# Topologically Sorted Source Nodes: [input_4], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_4 => add_3, add_4, mul_5, mul_6, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %unsqueeze_8 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_3 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_4 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %unsqueeze_15), kwargs = {})
#   return %add_4
triton_poi_fused__native_batch_norm_legit_no_training_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2409472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 200704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dh/cdh6iahui7pijevbp7vf34uetrq4sa2qghfyfij4khpuqrl2yn66.py
# Topologically Sorted Source Nodes: [input_6, x_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_6 => add_5, add_6, mul_7, mul_8, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   x_1 => add_7, erf_1, mul_10, mul_11, mul_9
# Graph fragment:
#   %convolution_2 : Tensor "f32[1, 256, 56, 56][802816, 1, 14336, 256]cuda:0" = PlaceHolder[target=convolution_2]
#   %arg12_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg14_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %add_6 : Tensor "f32[1, 256, 56, 56][802816, 1, 14336, 256]cuda:0" = PlaceHolder[target=add_6]
#   %unsqueeze_16 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_5 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_5,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_6 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %unsqueeze_23), kwargs = {})
#   %mul_9 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_6, 0.5), kwargs = {})
#   %mul_10 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_6, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_10,), kwargs = {})
#   %add_7 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %add_7), kwargs = {})
#   return %add_6,%mul_11
triton_poi_fused__native_batch_norm_legit_no_training_gelu_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 9637888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 802816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 256)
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wn/cwnfwc4dn25su5jshyudyxyks65bgaqtb254yul4nonxsz2wujob.py
# Topologically Sorted Source Nodes: [input_10, x_3, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
# Source node to ATen node mapping:
#   input_10 => add_11, add_12, mul_17, mul_18, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   x_3 => add_13
#   x_4 => add_14, erf_3, mul_19, mul_20, mul_21
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg22_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %arg25_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %add_4 : Tensor "f32[1, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=add_4]
#   %add_13 : Tensor "f32[1, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=add_13]
#   %unsqueeze_32 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg22_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %add_11 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg23_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg25_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_12 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %unsqueeze_39), kwargs = {})
#   %add_13 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %add_4), kwargs = {})
#   %mul_19 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_13, 0.5), kwargs = {})
#   %mul_20 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_13, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_20,), kwargs = {})
#   %add_14 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_21 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_19, %add_14), kwargs = {})
#   return %add_13,%mul_21
triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3212288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 200704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), None)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/al/calh6cnwujksj3sekkzcuwo4facly5yqeymwwa26klcsgjgpzi6w.py
# Topologically Sorted Source Nodes: [input_18, x_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_18 => add_25, add_26, mul_37, mul_38, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   x_9 => add_27, erf_7, mul_39, mul_40, mul_41
# Graph fragment:
#   %convolution_8 : Tensor "f32[1, 128, 56, 56][401408, 1, 7168, 128]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg42_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %arg45_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %add_26 : Tensor "f32[1, 128, 56, 56][401408, 1, 7168, 128]cuda:0" = PlaceHolder[target=add_26]
#   %unsqueeze_64 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_25 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_38 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_26 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_38, %unsqueeze_71), kwargs = {})
#   %mul_39 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 0.5), kwargs = {})
#   %mul_40 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_26, 0.7071067811865476), kwargs = {})
#   %erf_7 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_40,), kwargs = {})
#   %add_27 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_7, 1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_39, %add_27), kwargs = {})
#   return %add_26,%mul_41
triton_poi_fused__native_batch_norm_legit_no_training_gelu_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4818944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tx/ctxej627ktkayvne5vlfdxnqcyuxmdjp5mjw2xkwiqjqcuhrcegu.py
# Topologically Sorted Source Nodes: [input_20, x_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_20 => add_28, add_29, mul_42, mul_43, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   x_10 => add_30, erf_8, mul_44, mul_45, mul_46
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 128, 28, 28][100352, 1, 3584, 128]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg47_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %arg48_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %arg49_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %add_29 : Tensor "f32[1, 128, 28, 28][100352, 1, 3584, 128]cuda:0" = PlaceHolder[target=add_29]
#   %unsqueeze_72 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg47_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_73), kwargs = {})
#   %add_28 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg48_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_43 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg50_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_29 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %unsqueeze_79), kwargs = {})
#   %mul_44 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, 0.5), kwargs = {})
#   %mul_45 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_29, 0.7071067811865476), kwargs = {})
#   %erf_8 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_45,), kwargs = {})
#   %add_30 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_8, 1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %add_30), kwargs = {})
#   return %add_29,%mul_46
triton_poi_fused__native_batch_norm_legit_no_training_gelu_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1206272}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 128)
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hz/chzhvvdknm56x3gfqolpl2w2teo4ognhvvfwmkioeof6xa7inlmi.py
# Topologically Sorted Source Nodes: [input_22, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
# Source node to ATen node mapping:
#   input_22 => add_31, add_32, mul_47, mul_48, rsqrt_10, sub_10, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
#   x_11 => permute
# Graph fragment:
#   %convolution_10 : Tensor "f32[1, 128, 28, 28][100352, 1, 3584, 128]cuda:0" = PlaceHolder[target=convolution_10]
#   %arg52_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %arg53_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %arg54_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %unsqueeze_80 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %sub_10 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_81), kwargs = {})
#   %add_31 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg53_1, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_31,), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_10, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %mul_47 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %unsqueeze_83), kwargs = {})
#   %unsqueeze_84 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg54_1, -1), kwargs = {})
#   %unsqueeze_85 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_84, -1), kwargs = {})
#   %mul_48 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_47, %unsqueeze_85), kwargs = {})
#   %unsqueeze_86 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg55_1, -1), kwargs = {})
#   %unsqueeze_87 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_86, -1), kwargs = {})
#   %add_32 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_48, %unsqueeze_87), kwargs = {})
#   %permute : Tensor "f32[1, 28, 28, 128][100352, 28, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_32, [0, 2, 3, 1]), kwargs = {})
#   return %permute
triton_poi_fused__native_batch_norm_legit_no_training_permute_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_permute_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_permute_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 802816, 'x': 403456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_permute_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 28
    xnumel = 3584
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 128)
    tmp0 = tl.load(in_ptr0 + (x3 + 3584*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(out_ptr0 + (y0 + 28*x3), tmp11, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ns/cns7sdblr2w4noyrj2a3gtobthtlblflflhqxvs4wmsg2zgxyt2m.py
# Topologically Sorted Source Nodes: [view, transpose, x_12, x_13], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   transpose => permute_1
#   view => view
#   x_12 => clone, view_1
#   x_13 => add_33, add_34, mul_49, mul_50, rsqrt_11, sub_11, var_mean
# Graph fragment:
#   %permute : Tensor "f32[1, 28, 28, 128][100352, 1, 3584, 28]cuda:0" = PlaceHolder[target=permute]
#   %getitem_1 : Tensor "f32[16, 49, 1][49, 1, 784]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf35 : Tensor "f32[16, 49, 1][49, 1, 784]cuda:0" = PlaceHolder[target=buf35]
#   %arg57_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %arg58_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %view : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 196, 28, 7, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute, [1, 4, 7, 4, 7, 128]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 196, 7, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 25088, 6272, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [16, 49, 128]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_11 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_1, %getitem_1), kwargs = {})
#   %add_33 : Tensor "f32[16, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[16, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %mul_49 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_11), kwargs = {})
#   %mul_50 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_49, %arg57_1), kwargs = {})
#   %add_34 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_50, %arg58_1), kwargs = {})
#   return %getitem_1,%buf35,%add_34
triton_red_fused__unsafe_view_clone_native_layer_norm_transpose_view_10 = async_compile.triton('triton_red_fused__unsafe_view_clone_native_layer_norm_transpose_view_10', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_clone_native_layer_norm_transpose_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 803840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_clone_native_layer_norm_transpose_view_10(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 49)
    x1 = xindex // 49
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
        tmp0 = tl.load(in_ptr0 + (7*(x1 // 4) + 28*r0_2 + 3584*((x0 % 7)) + 25088*((x1 % 4)) + (x0 // 7)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp8 = tl.load(in_ptr0 + (7*(x1 // 4) + 28*r0_2 + 3584*((x0 % 7)) + 25088*((x1 % 4)) + (x0 // 7)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp9 = tmp8 - tmp2
        tmp10 = tl.full([1, 1], 128.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-05, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp15 = tmp9 * tmp14
        tmp17 = tmp15 * tmp16
        tmp19 = tmp17 + tmp18
        tl.store(out_ptr2 + (r0_2 + 128*x3), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wf/cwfm3a6aswvzntwhusqttrbard63g7oialqmav4tccvl25g6mqgz.py
# Topologically Sorted Source Nodes: [qkv, view_1, split, q_1, k_1, v_1, x_14], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   k_1 => permute_4
#   q_1 => permute_3
#   qkv => view_3
#   split => split_with_sizes
#   v_1 => permute_5
#   view_1 => view_4
#   x_14 => _scaled_dot_product_efficient_attention, constant_pad_nd, expand, slice_1
# Graph fragment:
#   %arg56_1 : Tensor "f32[4, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=arg56_1]
#   %view_3 : Tensor "f32[16, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm, [16, 49, 384]), kwargs = {})
#   %view_4 : Tensor "f32[16, 49, 4, 96][18816, 384, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_3, [16, 49, 4, -1]), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%view_4, [32, 32, 32], 3), kwargs = {})
#   %permute_3 : Tensor "f32[16, 4, 49, 32][18816, 96, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_2, [0, 2, 1, 3]), kwargs = {})
#   %permute_4 : Tensor "f32[16, 4, 49, 32][18816, 96, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_3, [0, 2, 1, 3]), kwargs = {})
#   %permute_5 : Tensor "f32[16, 4, 49, 32][18816, 96, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_4, [0, 2, 1, 3]), kwargs = {})
#   %constant_pad_nd : Tensor "f32[4, 49, 56][2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%arg56_1, [0, 7], 0.0), kwargs = {})
#   %slice_1 : Tensor "f32[4, 49, 49][2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd, -1, 0, 49), kwargs = {})
#   %expand : Tensor "f32[16, 4, 49, 49][0, 2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%slice_1, [16, 4, 49, 49]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_3, %permute_4, %permute_5, %expand, False), kwargs = {})
#   return %buf39
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 115248}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9604
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 49)
    x1 = xindex // 49
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 49, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (49*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 56, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp8, tmp11, tmp12)
    tmp14 = tl.where(tmp6, tmp7, tmp13)
    tl.store(out_ptr0 + (x0 + 56*x1), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ec/cecyrv22j3zgxkvdsvb4ui3lya3xqkdx6z4xqngcq3a32kh33rtz.py
# Topologically Sorted Source Nodes: [x_16, view_2, transpose_2, x_17, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.add]
# Source node to ATen node mapping:
#   transpose_2 => permute_8
#   view_2 => view_8
#   x_16 => add_tensor_29, view_7
#   x_17 => clone_1, view_9
#   x_18 => add_35
# Graph fragment:
#   %permute : Tensor "f32[1, 28, 28, 128][100352, 1, 3584, 28]cuda:0" = PlaceHolder[target=permute]
#   %arg62_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %mm_default_29 : Tensor "f32[784, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_tensor_29 : Tensor "f32[784, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_29), kwargs = {})
#   %view_7 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [16, 49, 128]), kwargs = {})
#   %view_8 : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 25088, 6272, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [1, 4, 4, 7, 7, 128]), kwargs = {})
#   %permute_8 : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 25088, 896, 6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 25088, 3584, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_8,), kwargs = {memory_format: torch.contiguous_format})
#   %view_9 : Tensor "f32[1, 28, 28, 128][100352, 3584, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 28, 28, 128]), kwargs = {})
#   %add_35 : Tensor "f32[1, 28, 28, 128][100352, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute, %view_9), kwargs = {})
#   return %add_35
triton_poi_fused__unsafe_view_add_addmm_clone_transpose_view_12 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_transpose_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_transpose_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 401408, 'x': 1204736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_transpose_view_12(in_ptr0, in_ptr1, in_ptr2, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 28
    xnumel = 3584
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 128)
    x2 = xindex // 128
    tmp0 = tl.load(in_ptr0 + (y0 + 28*x3), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1 + 128*((x2 % 7)) + 896*((y0 % 7)) + 6272*(x2 // 7) + 25088*(y0 // 7)), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(out_ptr0 + (x3 + 3584*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p5/cp55k7xsevjipp53de2syhl2qz3cemvc2sl3qgje3jcrn3y43rf2.py
# Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_24 => add_36, add_37, mul_51, mul_52, rsqrt_12, sub_12, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
# Graph fragment:
#   %convolution_11 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg64_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %arg66_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %arg67_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg67_1]
#   %unsqueeze_88 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_36 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg65_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_51, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %unsqueeze_95), kwargs = {})
#   return %add_37
triton_poi_fused__native_batch_norm_legit_no_training_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1206272}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 784
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/et/cet6pq5ogenvzlle7bvsz5tycr3w5vgjin5qqxyj6sjekivtiuwb.py
# Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_24 => add_36, add_37, mul_51, mul_52, rsqrt_12, sub_12, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   reshape_3 => view_10
#   x_20 => permute_10
#   x_21 => add_38, add_39, clone_2, mul_53, mul_54, rsqrt_13, sub_13, var_mean_1
# Graph fragment:
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0" = PlaceHolder[target=add_37]
#   %getitem_10 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf50 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=buf50]
#   %arg68_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %arg69_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %unsqueeze_88 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_36 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg65_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_51, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %unsqueeze_95), kwargs = {})
#   %view_10 : Tensor "f32[1, 128, 784][100352, 784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_37, [1, 128, 784]), kwargs = {})
#   %permute_10 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_10,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_2, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_13 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_2, %getitem_10), kwargs = {})
#   %add_38 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_38,), kwargs = {})
#   %mul_53 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %rsqrt_13), kwargs = {})
#   %mul_54 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_53, %arg68_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_54, %arg69_1), kwargs = {})
#   return %getitem_10,%buf50,%add_39
triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 401408, 'r0_': 803840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 128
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
        tmp0 = tl.load(in_ptr0 + (x0 + 784*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp8 = tl.load(in_ptr0 + (x0 + 784*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp9 = tmp8 - tmp2
        tmp10 = tl.full([1, 1], 128.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-05, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp15 = tmp9 * tmp14
        tmp17 = tmp15 * tmp16
        tmp19 = tmp17 + tmp18
        tl.store(out_ptr2 + (r0_1 + 128*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j6/cj6tyv7iuyb4rey7kvtt3jose6nyzktrn4vvzoah34xhnsslyqiq.py
# Topologically Sorted Source Nodes: [x_22, x_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_22 => add_tensor_28, view_12
#   x_23 => add_40, erf_9, mul_55, mul_56, mul_57
# Graph fragment:
#   %arg71_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %mm_default_28 : Tensor "f32[784, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_28]
#   %add_tensor_28 : Tensor "f32[784, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg71_1, %mm_default_28), kwargs = {})
#   %view_12 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_28, [1, 784, 512]), kwargs = {})
#   %mul_55 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_12, 0.5), kwargs = {})
#   %mul_56 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_12, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_56,), kwargs = {})
#   %add_40 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_57 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_55, %add_40), kwargs = {})
#   return %mul_57
triton_poi_fused__unsafe_view_addmm_gelu_15 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4818944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_15(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 512)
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


# kernel path: /workspace/work/survey/cache/qo/cqoppdd42od7aadi2amfrwchtrc54a3dqykz72btlj6ibnr6uhz6.py
# Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, view_4, transpose_4, x_28, x_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_24 => add_36, add_37, mul_51, mul_52, rsqrt_12, sub_12, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_25 => view_15
#   reshape_3 => view_10
#   transpose_4 => permute_13
#   view_4 => view_16
#   x_20 => permute_10
#   x_25 => add_tensor_27, view_14
#   x_27 => add_41
#   x_28 => clone_3, view_17
#   x_29 => add_42, add_43, mul_58, mul_59, rsqrt_14, sub_14, var_mean_2
# Graph fragment:
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0" = PlaceHolder[target=add_37]
#   %arg73_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_27 : Tensor "f32[784, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_27]
#   %getitem_12 : Tensor "f32[16, 49, 1][49, 1, 784]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf57 : Tensor "f32[16, 49, 1][49, 1, 784]cuda:0" = PlaceHolder[target=buf57]
#   %arg75_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %arg76_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg76_1]
#   %unsqueeze_88 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_36 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg65_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_51, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %unsqueeze_95), kwargs = {})
#   %view_10 : Tensor "f32[1, 128, 784][100352, 784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_37, [1, 128, 784]), kwargs = {})
#   %permute_10 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1]), kwargs = {})
#   %add_tensor_27 : Tensor "f32[784, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_27), kwargs = {})
#   %view_14 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_27, [1, 784, 128]), kwargs = {})
#   %add_41 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_10, %view_14), kwargs = {})
#   %view_15 : Tensor "f32[1, 28, 28, 128][100352, 28, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 28, 28, 128]), kwargs = {})
#   %view_16 : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 196, 28, 7, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 4, 7, 4, 7, 128]), kwargs = {})
#   %permute_13 : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 196, 7, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_16, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 25088, 6272, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_13,), kwargs = {memory_format: torch.contiguous_format})
#   %view_17 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [16, 49, 128]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_17, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_17, %getitem_12), kwargs = {})
#   %add_42 : Tensor "f32[16, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[16, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_58 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %mul_59 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %arg75_1), kwargs = {})
#   %add_43 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %arg76_1), kwargs = {})
#   return %getitem_12,%buf57,%add_43
triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_16 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_16', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 401408, 'r0_': 1205760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 49)
    x1 = xindex // 49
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
        tmp0 = tl.load(in_ptr0 + (7*((x1 % 4)) + 28*(x0 // 7) + 196*(x1 // 4) + 784*r0_2 + ((x0 % 7))), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_2 + 128*((x0 % 7)) + 896*((x1 % 4)) + 3584*(x0 // 7) + 25088*(x1 // 4)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask & xmask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp12 = tl.load(in_ptr0 + (7*((x1 % 4)) + 28*(x0 // 7) + 196*(x1 // 4) + 784*r0_2 + ((x0 % 7))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_2 + 128*((x0 % 7)) + 896*((x1 % 4)) + 3584*(x0 // 7) + 25088*(x1 // 4)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 128.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (r0_2 + 128*x3), tmp27, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mg/cmgvditpy5nt7e6s4e7526tvvu75lbxlqiowuq735j7dsx4ylb4k.py
# Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, x_32, view_6, transpose_6, x_33, x_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone]
# Source node to ATen node mapping:
#   input_24 => add_36, add_37, mul_51, mul_52, rsqrt_12, sub_12, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_25 => view_15
#   reshape_3 => view_10
#   transpose_6 => permute_20
#   view_6 => view_24
#   x_20 => permute_10
#   x_25 => add_tensor_27, view_14
#   x_27 => add_41
#   x_32 => add_tensor_26, view_23
#   x_33 => clone_4, view_25
#   x_34 => add_44
# Graph fragment:
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0" = PlaceHolder[target=add_37]
#   %arg73_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_27 : Tensor "f32[784, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_27]
#   %arg80_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %mm_default_26 : Tensor "f32[784, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_26]
#   %unsqueeze_88 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_36 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg65_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_51, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_52, %unsqueeze_95), kwargs = {})
#   %view_10 : Tensor "f32[1, 128, 784][100352, 784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_37, [1, 128, 784]), kwargs = {})
#   %permute_10 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_10, [0, 2, 1]), kwargs = {})
#   %add_tensor_27 : Tensor "f32[784, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_27), kwargs = {})
#   %view_14 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_27, [1, 784, 128]), kwargs = {})
#   %add_41 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_10, %view_14), kwargs = {})
#   %view_15 : Tensor "f32[1, 28, 28, 128][100352, 28, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 28, 28, 128]), kwargs = {})
#   %add_tensor_26 : Tensor "f32[784, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg80_1, %mm_default_26), kwargs = {})
#   %view_23 : Tensor "f32[16, 49, 128][6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_26, [16, 49, 128]), kwargs = {})
#   %view_24 : Tensor "f32[1, 4, 4, 7, 7, 128][100352, 25088, 6272, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_23, [1, 4, 4, 7, 7, 128]), kwargs = {})
#   %permute_20 : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 25088, 896, 6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 4, 7, 4, 7, 128][100352, 25088, 3584, 896, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_20,), kwargs = {memory_format: torch.contiguous_format})
#   %view_25 : Tensor "f32[1, 28, 28, 128][100352, 3584, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 28, 28, 128]), kwargs = {})
#   %add_44 : Tensor "f32[1, 28, 28, 128][100352, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %view_25), kwargs = {})
#   return %add_44
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_transpose_view_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_transpose_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_transpose_view_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 401408, 'x': 1606656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_transpose_view_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 784
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 28)
    y1 = yindex // 28
    tmp0 = tl.load(in_ptr0 + (y3 + 784*x2), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x2), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x2 + 128*y3), xmask & ymask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x2 + 128*((y0 % 7)) + 896*((y1 % 7)) + 6272*(y0 // 7) + 25088*(y1 // 7)), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x2 + 128*y3), tmp8, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3m/c3mp27mvgsln7ejcmrzb4ftsnimlfiqw6vb6zf5ugkq5iefek6ea.py
# Topologically Sorted Source Nodes: [input_27, reshape_7, x_36, x_41, x_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   input_27 => add_45, add_46, mul_60, mul_61, rsqrt_15, sub_15, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99
#   reshape_7 => view_26
#   x_36 => permute_22
#   x_41 => add_tensor_24, view_30
#   x_43 => add_50
# Graph fragment:
#   %add_46 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0" = PlaceHolder[target=add_46]
#   %arg91_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg91_1]
#   %mm_default_24 : Tensor "f32[784, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_24]
#   %unsqueeze_96 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg82_1, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_97), kwargs = {})
#   %add_45 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg83_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_45,), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %add_46 : Tensor "f32[1, 128, 28, 28][100352, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %unsqueeze_103), kwargs = {})
#   %view_26 : Tensor "f32[1, 128, 784][100352, 784, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_46, [1, 128, 784]), kwargs = {})
#   %permute_22 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_26, [0, 2, 1]), kwargs = {})
#   %add_tensor_24 : Tensor "f32[784, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg91_1, %mm_default_24), kwargs = {})
#   %view_30 : Tensor "f32[1, 784, 128][100352, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [1, 784, 128]), kwargs = {})
#   %add_50 : Tensor "f32[1, 784, 128][100352, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_22, %view_30), kwargs = {})
#   return %add_50
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 401408, 'x': 1204736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_18(in_out_ptr0, in_ptr0, in_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 784
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 784*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x1 + 128*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x1 + 128*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w6/cw6y4jedclenjwanhp6qjwhfdwkknjioz52rra3jb3sjnror6336.py
# Topologically Sorted Source Nodes: [input_30, x_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_30 => add_51, add_52, mul_67, mul_68, rsqrt_17, sub_17, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
#   x_45 => add_53, erf_11, mul_69, mul_70, mul_71
# Graph fragment:
#   %convolution_13 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0" = PlaceHolder[target=convolution_13]
#   %arg93_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %arg95_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %arg96_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %add_52 : Tensor "f32[1, 160, 28, 28][125440, 1, 4480, 160]cuda:0" = PlaceHolder[target=add_52]
#   %unsqueeze_104 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg93_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_105), kwargs = {})
#   %add_51 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg94_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_51,), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %mul_67 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg95_1, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_68 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_67, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg96_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_52 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_68, %unsqueeze_111), kwargs = {})
#   %mul_69 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_52, 0.5), kwargs = {})
#   %mul_70 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_52, 0.7071067811865476), kwargs = {})
#   %erf_11 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_70,), kwargs = {})
#   %add_53 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_11, 1), kwargs = {})
#   %mul_71 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_69, %add_53), kwargs = {})
#   return %add_52,%mul_71
triton_poi_fused__native_batch_norm_legit_no_training_gelu_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 501760, 'x': 1006080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 784
    xnumel = 160
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 784*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1, 1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1, 1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x1 + 160*y0), tmp19, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kx/ckxgbjec5j3yeefexos3mgkeox4tzhbsjzpx3epdobdsmxukwcfy.py
# Topologically Sorted Source Nodes: [input_32, x_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_32 => add_54, add_55, mul_72, mul_73, rsqrt_18, sub_18, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   x_46 => add_56, erf_12, mul_74, mul_75, mul_76
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_14]
#   %arg98_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %arg101_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg101_1]
#   %add_55 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=add_55]
#   %unsqueeze_112 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg98_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_54 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg99_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_72 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_73 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_55 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %unsqueeze_119), kwargs = {})
#   %mul_74 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_55, 0.5), kwargs = {})
#   %mul_75 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_55, 0.7071067811865476), kwargs = {})
#   %erf_12 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_75,), kwargs = {})
#   %add_56 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_12, 1), kwargs = {})
#   %mul_76 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %add_56), kwargs = {})
#   return %add_55,%mul_76
triton_poi_fused__native_batch_norm_legit_no_training_gelu_20 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 378880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 160)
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d7/cd7u5a6uvlmixkhdubx4thvqeaa446kqtm6tevfw4h6jrm7qoozm.py
# Topologically Sorted Source Nodes: [input_34, x_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
# Source node to ATen node mapping:
#   input_34 => add_57, add_58, mul_77, mul_78, rsqrt_19, sub_19, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
#   x_47 => permute_26
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg103_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %unsqueeze_120 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg103_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_19 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %add_57 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_77 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_58 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %unsqueeze_127), kwargs = {})
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_58, [0, 2, 3, 1]), kwargs = {})
#   return %permute_26
triton_poi_fused__native_batch_norm_legit_no_training_permute_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_permute_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_permute_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 250880, 'x': 128000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_permute_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14
    xnumel = 2240
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 160)
    tmp0 = tl.load(in_ptr0 + (x3 + 2240*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(out_ptr0 + (y0 + 14*x3), tmp11, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ma/cmazzoy7mm7u4vsnhmpsrziy65srpgpxmoumbsotdlsialajethk.py
# Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_48 => view_32
#   x_49 => clone_6, var_mean_4
# Graph fragment:
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 1, 2240, 14]cuda:0" = PlaceHolder[target=permute_26]
#   %view_32 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [1, 196, 160]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_32,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf87,%buf88,%buf89
triton_red_fused_native_layer_norm_view_22 = async_compile.triton('triton_red_fused_native_layer_norm_view_22', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_native_layer_norm_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 9408, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_native_layer_norm_view_22(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 392
    r0_numel = 80
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 2)
    x1 = xindex // 2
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
        tmp0 = tl.load(in_ptr0 + (14*r0_2 + 1120*x0 + 2240*((x1 % 14)) + (x1 // 14)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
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


# kernel path: /workspace/work/survey/cache/a6/ca6z74zppdpy4o7imoosvkbccrsbb4mbhofifxzf5an45mzltgdw.py
# Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_48 => view_32
#   x_49 => clone_6, var_mean_4
# Graph fragment:
#   %buf87 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf87]
#   %buf88 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf88]
#   %buf89 : Tensor "f32[1, 196, 1, 2][392, 2, 392, 1]cuda:0" = PlaceHolder[target=buf89]
#   %view_32 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [1, 196, 160]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_32,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_23,%buf91
triton_per_fused_native_layer_norm_view_23 = async_compile.triton('triton_per_fused_native_layer_norm_view_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_view_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 3136, 'r0_': 1176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_view_23(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/fj/cfjmxmxdghpfqyw56csuk4zcei7cch4daj6oxhx7zc5srcdyhuaj.py
# Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_48 => view_32
#   x_49 => add_59, add_60, clone_6, mul_79, mul_80, rsqrt_20, sub_20, var_mean_4
# Graph fragment:
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 1, 2240, 14]cuda:0" = PlaceHolder[target=permute_26]
#   %getitem_23 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf91 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf91]
#   %arg108_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %arg109_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %view_32 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_26, [1, 196, 160]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_32,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_6, %getitem_23), kwargs = {})
#   %add_59 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_59,), kwargs = {})
#   %mul_79 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_20), kwargs = {})
#   %mul_80 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %arg108_1), kwargs = {})
#   %add_60 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_80, %arg109_1), kwargs = {})
#   return %add_60
triton_poi_fused_native_layer_norm_view_24 = async_compile.triton('triton_poi_fused_native_layer_norm_view_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'z': 16, 'y': 16, 'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid3D', 'kernel_name': 'triton_poi_fused_native_layer_norm_view_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'z': 125440, 'y': 0, 'x': 253728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_native_layer_norm_view_24(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 14
    ynumel = 14
    xnumel = 160
    zoffset = tl.program_id(2) * ZBLOCK
    zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
    zmask = zindex < znumel
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y1 = yindex
    z0 = zindex
    tmp0 = tl.load(in_ptr0 + (z0 + 14*x2 + 2240*y1), xmask & ymask & zmask)
    tmp1 = tl.load(in_ptr1 + (y1 + 14*z0), ymask & zmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y1 + 14*z0), ymask & zmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x2), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1, 1], 160.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2 + 160*y1 + 2240*z0), tmp13, xmask & ymask & zmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nu/cnu3fiedg3aagpzu5jo5atqa3nynp7zpmc6n2lnhsexnggq2rkut.py
# Topologically Sorted Source Nodes: [qkv_2, view_8, split_2, q_5, k_5, v_5, x_50], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   k_5 => permute_29
#   q_5 => permute_28
#   qkv_2 => view_34
#   split_2 => split_with_sizes_2
#   v_5 => permute_30
#   view_8 => view_35
#   x_50 => _scaled_dot_product_efficient_attention_2, constant_pad_nd_2, expand_2, slice_3
# Graph fragment:
#   %arg107_1 : Tensor "f32[5, 196, 196][38416, 196, 1]cuda:0" = PlaceHolder[target=arg107_1]
#   %view_34 : Tensor "f32[1, 196, 480][94080, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_8, [1, 196, 480]), kwargs = {})
#   %view_35 : Tensor "f32[1, 196, 5, 96][94080, 480, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_34, [1, 196, 5, -1]), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%view_35, [32, 32, 32], 3), kwargs = {})
#   %permute_28 : Tensor "f32[1, 5, 196, 32][94080, 96, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_24, [0, 2, 1, 3]), kwargs = {})
#   %permute_29 : Tensor "f32[1, 5, 196, 32][94080, 96, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_25, [0, 2, 1, 3]), kwargs = {})
#   %permute_30 : Tensor "f32[1, 5, 196, 32][94080, 96, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_26, [0, 2, 1, 3]), kwargs = {})
#   %constant_pad_nd_2 : Tensor "f32[5, 196, 200][39200, 200, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%arg107_1, [0, 4], 0.0), kwargs = {})
#   %slice_3 : Tensor "f32[5, 196, 196][39200, 200, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_2, -1, 0, 196), kwargs = {})
#   %expand_2 : Tensor "f32[1, 5, 196, 196][196000, 39200, 200, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%slice_3, [1, 5, 196, 196]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_2 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_28, %permute_29, %permute_30, %expand_2, False), kwargs = {})
#   return %buf95
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2304960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192080
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 196)
    x1 = xindex // 196
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 196, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (196*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 200, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp8, tmp11, tmp12)
    tmp14 = tl.where(tmp6, tmp7, tmp13)
    tl.store(out_ptr0 + (x0 + 200*x1), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lh/clht5x7d2tiea3pbyz4tu3swgbzlaj56egbftphrxgi4hksj5jwm.py
# Topologically Sorted Source Nodes: [x_52, x_53, x_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add]
# Source node to ATen node mapping:
#   x_52 => add_tensor_23, view_38
#   x_53 => view_39
#   x_54 => add_61
# Graph fragment:
#   %permute_26 : Tensor "f32[1, 14, 14, 160][31360, 1, 2240, 14]cuda:0" = PlaceHolder[target=permute_26]
#   %arg113_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %mm_default_23 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %add_tensor_23 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, %mm_default_23), kwargs = {})
#   %view_38 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [1, 196, 160]), kwargs = {})
#   %view_39 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_38, [1, 14, 14, 160]), kwargs = {})
#   %add_61 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_26, %view_39), kwargs = {})
#   return %add_61
triton_poi_fused__unsafe_view_add_addmm_view_26 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_view_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_view_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 376960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_view_26(in_out_ptr0, in_ptr0, in_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14
    xnumel = 2240
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 160)
    tmp0 = tl.load(in_ptr0 + (y0 + 14*x3), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x3 + 2240*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x3 + 2240*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fe/cfe5aeyjoknzcyj6tx5uwx2e6ezi4h6hw4bj6l4hkneuj73fbrbq.py
# Topologically Sorted Source Nodes: [input_36], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
# Graph fragment:
#   %convolution_16 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=convolution_16]
#   %arg115_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %arg116_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   return %add_63
triton_poi_fused__native_batch_norm_legit_no_training_27 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_27', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 378880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 196
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ae/caei4gyhgrijaauuq6ztyul5huqjdfep2gqq3fuu7xy3ayaciyaz.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_57 => clone_7, var_mean_5
# Graph fragment:
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_63]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_34,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_7, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf105,%buf106,%buf107
triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 134848, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 392
    r0_numel = 80
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 196)
    x1 = xindex // 196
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
        tmp0 = tl.load(in_ptr0 + (x0 + 196*r0_2 + 15680*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/4p/c4pawoij76s746sjxtaqzj4kzh75s2njqy2nswid677re6aditzq.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_57 => clone_7, var_mean_5
# Graph fragment:
#   %buf105 : Tensor "f32[1, 196, 1, 2][392, 1, 392, 196]cuda:0" = PlaceHolder[target=buf105]
#   %buf106 : Tensor "f32[1, 196, 1, 2][392, 1, 392, 196]cuda:0" = PlaceHolder[target=buf106]
#   %buf107 : Tensor "f32[1, 196, 1, 2][392, 1, 392, 196]cuda:0" = PlaceHolder[target=buf107]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_34,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_7, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_32,%buf109
triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 7840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (x0 + 196*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 196*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 196*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/jb/cjbnqvvyetpxllahexp46todhlaqekmeee6vjolb2cibrbhwiiwq.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_57 => add_64, add_65, clone_7, mul_83, mul_84, rsqrt_22, sub_22, var_mean_5
# Graph fragment:
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_63]
#   %getitem_32 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_32]
#   %buf109 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf109]
#   %arg119_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %arg120_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg120_1]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_34,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_22 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_7, %getitem_32), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_31, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_83 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %rsqrt_22), kwargs = {})
#   %mul_84 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_83, %arg119_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_84, %arg120_1), kwargs = {})
#   return %add_65
triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 253728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 160
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 196*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 160.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 160*y0), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/56/c56deyjlo27lvg33zpsi5txptogg3a346fdorer6akwkeqyeyogb.py
# Topologically Sorted Source Nodes: [x_58, x_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_58 => add_tensor_22, view_42
#   x_59 => add_66, erf_13, mul_85, mul_86, mul_87
# Graph fragment:
#   %arg122_1 : Tensor "f32[640][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %mm_default_22 : Tensor "f32[196, 640][640, 1]cuda:0" = PlaceHolder[target=mm_default_22]
#   %add_tensor_22 : Tensor "f32[196, 640][640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg122_1, %mm_default_22), kwargs = {})
#   %view_42 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 196, 640]), kwargs = {})
#   %mul_85 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_42, 0.5), kwargs = {})
#   %mul_86 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_42, 0.7071067811865476), kwargs = {})
#   %erf_13 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_86,), kwargs = {})
#   %add_66 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_13, 1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_85, %add_66), kwargs = {})
#   return %mul_87
triton_poi_fused__unsafe_view_addmm_gelu_31 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_31', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1507840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_31(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 125440
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 640)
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


# kernel path: /workspace/work/survey/cache/xa/cxakayvlhog5vruypwod43rr5scvutxtkg22n3nyzj3dlatoqdaf.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_37 => view_45
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_61 => add_tensor_21, view_44
#   x_63 => add_67
#   x_64 => view_46
#   x_65 => clone_8, var_mean_6
# Graph fragment:
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_63]
#   %arg124_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %mm_default_21 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %add_tensor_21 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg124_1, %mm_default_21), kwargs = {})
#   %view_44 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [1, 196, 160]), kwargs = {})
#   %add_67 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_34, %view_44), kwargs = {})
#   %view_45 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, 14, 14, 160]), kwargs = {})
#   %view_46 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_45, [1, 196, 160]), kwargs = {})
#   %clone_8 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_46,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_8, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf115,%buf116,%buf117
triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 2352, 'r0_': 126080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 2
    r0_numel = 80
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
        tmp0 = tl.load(in_ptr0 + (y0 + 196*r0_2 + 15680*x1), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2 + 80*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_2 + 80*x1 + 160*y0), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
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


# kernel path: /workspace/work/survey/cache/sb/csbbjq7stqunhmfgszzflniyau7iz5geqs36cvvakitfd3tke46g.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_37 => view_45
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_61 => add_tensor_21, view_44
#   x_63 => add_67
#   x_64 => view_46
#   x_65 => add_68, add_69, clone_8, mul_88, mul_89, rsqrt_23, sub_23, var_mean_6
# Graph fragment:
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_63]
#   %arg124_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %mm_default_21 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %getitem_34 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_34]
#   %buf119 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf119]
#   %arg126_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %arg127_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %add_tensor_21 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg124_1, %mm_default_21), kwargs = {})
#   %view_44 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [1, 196, 160]), kwargs = {})
#   %add_67 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_34, %view_44), kwargs = {})
#   %view_45 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, 14, 14, 160]), kwargs = {})
#   %view_46 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_45, [1, 196, 160]), kwargs = {})
#   %clone_8 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_46,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_8, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_8, %getitem_34), kwargs = {})
#   %add_68 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_33, 1e-05), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_89 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_88, %arg126_1), kwargs = {})
#   %add_69 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %arg127_1), kwargs = {})
#   return %add_69
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 379808}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 160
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
    tmp2 = tl.load(in_ptr2 + (x1 + 160*y0), xmask & ymask)
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tmp4 - tmp5
    tmp8 = tl.full([1, 1], 160.0, tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.full([1, 1], 1e-05, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tmp6 * tmp12
    tmp15 = tmp13 * tmp14
    tmp17 = tmp15 + tmp16
    tl.store(out_ptr0 + (x1 + 160*y0), tmp17, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p7/cp74jegjaziwmitl3li2nkcw2ww74k3zjpntit4ycfoh53wuhtgl.py
# Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_68, x_69, x_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   input_36 => add_62, add_63, mul_81, mul_82, rsqrt_21, sub_21, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_37 => view_45
#   reshape_10 => view_40
#   x_56 => permute_34
#   x_61 => add_tensor_21, view_44
#   x_63 => add_67
#   x_68 => add_tensor_20, view_52
#   x_69 => view_53
#   x_70 => add_70
# Graph fragment:
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_63]
#   %arg124_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %mm_default_21 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %arg131_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %mm_default_20 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_20]
#   %unsqueeze_128 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_62 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_62,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_63 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_135), kwargs = {})
#   %view_40 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_63, [1, 160, 196]), kwargs = {})
#   %permute_34 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1]), kwargs = {})
#   %add_tensor_21 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg124_1, %mm_default_21), kwargs = {})
#   %view_44 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [1, 196, 160]), kwargs = {})
#   %add_67 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_34, %view_44), kwargs = {})
#   %view_45 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, 14, 14, 160]), kwargs = {})
#   %add_tensor_20 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg131_1, %mm_default_20), kwargs = {})
#   %view_52 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_20, [1, 196, 160]), kwargs = {})
#   %view_53 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_52, [1, 14, 14, 160]), kwargs = {})
#   %add_70 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_45, %view_53), kwargs = {})
#   return %add_70
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 503040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 160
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
    tmp2 = tl.load(in_out_ptr0 + (x1 + 160*y0), xmask & ymask)
    tmp5 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x1 + 160*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x1 + 160*y0), tmp8, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cr/ccrt6bx5t4nyixjsqzsqvispv6ok2cqxah2qpp3l2posiwofndx7.py
# Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_141, x_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   input_51 => add_107, add_108, mul_126, mul_127, rsqrt_36, sub_36, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175
#   reshape_25 => view_110
#   x_136 => permute_84
#   x_141 => add_tensor_6, view_114
#   x_143 => add_112
# Graph fragment:
#   %add_108 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0" = PlaceHolder[target=add_108]
#   %arg214_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg214_1]
#   %mm_default_6 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %unsqueeze_168 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg205_1, -1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, -1), kwargs = {})
#   %sub_36 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %unsqueeze_169), kwargs = {})
#   %add_107 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg206_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_107,), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_126 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %mul_127 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_126, %unsqueeze_173), kwargs = {})
#   %unsqueeze_174 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg208_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %add_108 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_127, %unsqueeze_175), kwargs = {})
#   %view_110 : Tensor "f32[1, 160, 196][31360, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_108, [1, 160, 196]), kwargs = {})
#   %permute_84 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_110, [0, 2, 1]), kwargs = {})
#   %add_tensor_6 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg214_1, %mm_default_6), kwargs = {})
#   %view_114 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 196, 160]), kwargs = {})
#   %add_112 : Tensor "f32[1, 196, 160][31360, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_84, %view_114), kwargs = {})
#   return %add_112
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 125440, 'x': 376960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_35(in_out_ptr0, in_ptr0, in_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 160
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
    tmp2 = tl.load(in_out_ptr0 + (x1 + 160*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x1 + 160*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vg/cvgryp7oslfdqx72r2auoxa2o37pt6nybwqf62z4usic3vuy4faw.py
# Topologically Sorted Source Nodes: [input_54, x_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_54 => add_113, add_114, mul_133, mul_134, rsqrt_38, sub_38, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   x_145 => add_115, erf_19, mul_135, mul_136, mul_137
# Graph fragment:
#   %convolution_22 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0" = PlaceHolder[target=convolution_22]
#   %arg216_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg216_1]
#   %arg217_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %add_114 : Tensor "f32[1, 320, 14, 14][62720, 1, 4480, 320]cuda:0" = PlaceHolder[target=add_114]
#   %unsqueeze_176 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg216_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_177), kwargs = {})
#   %add_113 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg217_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_113,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_133 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_134 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_133, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_114 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_134, %unsqueeze_183), kwargs = {})
#   %mul_135 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_114, 0.5), kwargs = {})
#   %mul_136 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_114, 0.7071067811865476), kwargs = {})
#   %erf_19 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_136,), kwargs = {})
#   %add_115 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_19, 1), kwargs = {})
#   %mul_137 : Tensor "f32[1, 320, 14, 14][62720, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_135, %add_115), kwargs = {})
#   return %add_114,%mul_137
triton_poi_fused__native_batch_norm_legit_no_training_gelu_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 250880, 'x': 506880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 196
    xnumel = 320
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
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp12 = tl.full([1, 1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1, 1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x1 + 320*y0), tmp19, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dq/cdqjqqooejuvjjbtsft3sdotdzbu5vfyoc3bqozqrrxytvrckiik.py
# Topologically Sorted Source Nodes: [input_56, x_146], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   input_56 => add_116, add_117, mul_138, mul_139, rsqrt_39, sub_39, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191
#   x_146 => add_118, erf_20, mul_140, mul_141, mul_142
# Graph fragment:
#   %convolution_23 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=convolution_23]
#   %arg221_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg221_1]
#   %arg222_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg222_1]
#   %arg223_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %arg224_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg224_1]
#   %add_117 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=add_117]
#   %unsqueeze_184 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg221_1, -1), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_184, -1), kwargs = {})
#   %sub_39 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_23, %unsqueeze_185), kwargs = {})
#   %add_116 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg222_1, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_116,), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_39, -1), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, -1), kwargs = {})
#   %mul_138 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_187), kwargs = {})
#   %unsqueeze_188 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg223_1, -1), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_188, -1), kwargs = {})
#   %mul_139 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_138, %unsqueeze_189), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg224_1, -1), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_190, -1), kwargs = {})
#   %add_117 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_139, %unsqueeze_191), kwargs = {})
#   %mul_140 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_117, 0.5), kwargs = {})
#   %mul_141 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_117, 0.7071067811865476), kwargs = {})
#   %erf_20 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_141,), kwargs = {})
#   %add_118 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_20, 1), kwargs = {})
#   %mul_142 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_140, %add_118), kwargs = {})
#   return %add_117,%mul_142
triton_poi_fused__native_batch_norm_legit_no_training_gelu_37 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_gelu_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_gelu_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 193280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_gelu_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 320)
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
    tmp12 = tl.full([1], 0.5, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp15 = tmp11 * tmp14
    tmp16 = libdevice.erf(tmp15)
    tmp17 = tl.full([1], 1.0, tl.float32)
    tmp18 = tmp16 + tmp17
    tmp19 = tmp13 * tmp18
    tl.store(in_out_ptr0 + (x2), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2z/c2zf26u7vmhfb2mdjuq46p2sbnfk36uhom66uev472douuizc54r.py
# Topologically Sorted Source Nodes: [input_58, x_147], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
# Source node to ATen node mapping:
#   input_58 => add_119, add_120, mul_143, mul_144, rsqrt_40, sub_40, unsqueeze_192, unsqueeze_193, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199
#   x_147 => permute_88
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg226_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg226_1]
#   %arg227_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg227_1]
#   %arg228_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg228_1]
#   %arg229_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %unsqueeze_192 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg226_1, -1), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_193), kwargs = {})
#   %add_119 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg227_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_119,), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, -1), kwargs = {})
#   %mul_143 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_195), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg228_1, -1), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_196, -1), kwargs = {})
#   %mul_144 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_143, %unsqueeze_197), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg229_1, -1), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, -1), kwargs = {})
#   %add_120 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_144, %unsqueeze_199), kwargs = {})
#   %permute_88 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_120, [0, 2, 3, 1]), kwargs = {})
#   return %permute_88
triton_poi_fused__native_batch_norm_legit_no_training_permute_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_permute_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_permute_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 109760, 'x': 67840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_permute_38(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 7
    xnumel = 2240
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 320)
    tmp0 = tl.load(in_ptr0 + (x3 + 2240*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(out_ptr0 + (y0 + 7*x3), tmp11, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ht/chtfa6ntxude42nrxliple66jmoa3omkmc5wxjtbvdujfue6vabl.py
# Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_148 => view_116
#   x_149 => clone_18, var_mean_16
# Graph fragment:
#   %permute_88 : Tensor "f32[1, 7, 7, 320][15680, 1, 2240, 7]cuda:0" = PlaceHolder[target=permute_88]
#   %view_116 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_88, [1, 49, 320]), kwargs = {})
#   %clone_18 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_116,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_18, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf264,%buf265,%buf266
triton_red_fused_native_layer_norm_view_39 = async_compile.triton('triton_red_fused_native_layer_norm_view_39', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_native_layer_norm_view_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 3528, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_native_layer_norm_view_39(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 147
    r0_numel = 107
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 3)
    x1 = xindex // 3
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
        tmp0 = (r0_2 + 107*x0).to(tl.int32)
        tmp1 = tl.full([1, 1], 320, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (7*r0_2 + 749*x0 + 2240*((x1 % 7)) + (x1 // 7)), r0_mask & tmp2 & xmask, eviction_policy='evict_last', other=0.0)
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


# kernel path: /workspace/work/survey/cache/a5/ca5xr4ipxtbc3y3jmyxbnnh3cg23vu32dqd5a7b5lgzvse2kb45v.py
# Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_148 => view_116
#   x_149 => clone_18, var_mean_16
# Graph fragment:
#   %buf264 : Tensor "f32[1, 49, 1, 3][147, 3, 147, 1]cuda:0" = PlaceHolder[target=buf264]
#   %buf265 : Tensor "f32[1, 49, 1, 3][147, 3, 147, 1]cuda:0" = PlaceHolder[target=buf265]
#   %buf266 : Tensor "f32[1, 49, 1, 3][147, 3, 147, 1]cuda:0" = PlaceHolder[target=buf266]
#   %view_116 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_88, [1, 49, 320]), kwargs = {})
#   %clone_18 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_116,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_18, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_89,%buf268
triton_per_fused_native_layer_norm_view_40 = async_compile.triton('triton_per_fused_native_layer_norm_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 4},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_view_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 784, 'r0_': 661}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_view_40(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 3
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 3*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 3*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 3*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/u6/cu6i23r3yhpiq6viekjgfw3kxcshrc6gkzi3plj5a3ycjtqbrs45.py
# Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_148 => view_116
#   x_149 => add_121, add_122, clone_18, mul_145, mul_146, rsqrt_41, sub_41, var_mean_16
# Graph fragment:
#   %permute_88 : Tensor "f32[1, 7, 7, 320][15680, 1, 2240, 7]cuda:0" = PlaceHolder[target=permute_88]
#   %getitem_89 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_89]
#   %buf268 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf268]
#   %arg231_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %arg232_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %view_116 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_88, [1, 49, 320]), kwargs = {})
#   %clone_18 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_116,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_18, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_41 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_18, %getitem_89), kwargs = {})
#   %add_121 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_88, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %mul_145 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %rsqrt_41), kwargs = {})
#   %mul_146 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_145, %arg231_1), kwargs = {})
#   %add_122 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_146, %arg232_1), kwargs = {})
#   return %add_122
triton_poi_fused_native_layer_norm_view_41 = async_compile.triton('triton_poi_fused_native_layer_norm_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_native_layer_norm_view_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_native_layer_norm_view_41(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 320)
    x1 = xindex // 320
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (7*x0 + 2240*((x1 % 7)) + (x1 // 7)), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 320.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/f6/cf65fgquunmkey67mqitpwll42qhiwxfvu3zt7c7d6pcyfmquv2a.py
# Topologically Sorted Source Nodes: [qkv_8, view_26, split_8, q_17, k_17, v_17, x_150], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   k_17 => permute_91
#   q_17 => permute_90
#   qkv_8 => view_118
#   split_8 => split_with_sizes_8
#   v_17 => permute_92
#   view_26 => view_119
#   x_150 => _scaled_dot_product_efficient_attention_8, constant_pad_nd_8, expand_8, slice_9
# Graph fragment:
#   %arg230_1 : Tensor "f32[10, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=arg230_1]
#   %view_118 : Tensor "f32[1, 49, 960][47040, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_32, [1, 49, 960]), kwargs = {})
#   %view_119 : Tensor "f32[1, 49, 10, 96][47040, 960, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_118, [1, 49, 10, -1]), kwargs = {})
#   %split_with_sizes_8 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%view_119, [32, 32, 32], 3), kwargs = {})
#   %permute_90 : Tensor "f32[1, 10, 49, 32][47040, 96, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_90, [0, 2, 1, 3]), kwargs = {})
#   %permute_91 : Tensor "f32[1, 10, 49, 32][47040, 96, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_91, [0, 2, 1, 3]), kwargs = {})
#   %permute_92 : Tensor "f32[1, 10, 49, 32][47040, 96, 960, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%getitem_92, [0, 2, 1, 3]), kwargs = {})
#   %constant_pad_nd_8 : Tensor "f32[10, 49, 56][2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.constant_pad_nd.default](args = (%arg230_1, [0, 7], 0.0), kwargs = {})
#   %slice_9 : Tensor "f32[10, 49, 49][2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%constant_pad_nd_8, -1, 0, 49), kwargs = {})
#   %expand_8 : Tensor "f32[1, 10, 49, 49][27440, 2744, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%slice_9, [1, 10, 49, 49]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_8 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_90, %permute_91, %permute_92, %expand_8, False), kwargs = {})
#   return %buf272
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 288120}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24010
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 49)
    x1 = xindex // 49
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 49, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (49*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 56, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.full([1], 0.0, tl.float32)
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp8, tmp11, tmp12)
    tmp14 = tl.where(tmp6, tmp7, tmp13)
    tl.store(out_ptr0 + (x0 + 56*x1), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i3/ci325qlw5y4nxb3ksgpym66mte25jzvlemutd6hmaixirmaa5alt.py
# Topologically Sorted Source Nodes: [x_152, x_153, x_154], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add]
# Source node to ATen node mapping:
#   x_152 => add_tensor_5, view_122
#   x_153 => view_123
#   x_154 => add_123
# Graph fragment:
#   %permute_88 : Tensor "f32[1, 7, 7, 320][15680, 1, 2240, 7]cuda:0" = PlaceHolder[target=permute_88]
#   %arg236_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %mm_default_5 : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_tensor_5 : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg236_1, %mm_default_5), kwargs = {})
#   %view_122 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 49, 320]), kwargs = {})
#   %view_123 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_122, [1, 7, 7, 320]), kwargs = {})
#   %add_123 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_88, %view_123), kwargs = {})
#   return %add_123
triton_poi_fused__unsafe_view_add_addmm_view_43 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_view_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_view_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 54880, 'x': 189440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_view_43(in_out_ptr0, in_ptr0, in_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 7
    xnumel = 2240
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x3 = xindex
    y0 = yindex
    x1 = (xindex % 320)
    tmp0 = tl.load(in_ptr0 + (y0 + 7*x3), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x3 + 2240*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x3 + 2240*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/73/c73omklt65g3y3o7widf3gp3eyuvrdax4wc3ivx5zibx3nrhtkft.py
# Topologically Sorted Source Nodes: [input_60], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
# Graph fragment:
#   %convolution_25 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg238_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %arg239_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %arg240_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %arg241_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg241_1]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   return %add_125
triton_poi_fused__native_batch_norm_legit_no_training_44 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 193280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_44(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x1 = xindex // 49
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mq/cmqaheh6h2eplpwn6v2ehskahgqkbdy5mzxyazfzdluwygswapcx.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_157 => clone_19, var_mean_17
# Graph fragment:
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_125]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %clone_19 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_96,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_19, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf282,%buf283,%buf284
triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 66248, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 147
    r0_numel = 107
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 49
    x0 = (xindex % 49)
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
        tmp0 = (r0_2 + 107*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 320, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 49*r0_2 + 5243*x1), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/cv/ccvsbgfq4xk3wsy6fd7gwfyg6oiwqysjkdeyidx553aotpf4o622.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_157 => clone_19, var_mean_17
# Graph fragment:
#   %buf282 : Tensor "f32[1, 49, 1, 3][147, 1, 147, 49]cuda:0" = PlaceHolder[target=buf282]
#   %buf283 : Tensor "f32[1, 49, 1, 3][147, 1, 147, 49]cuda:0" = PlaceHolder[target=buf283]
#   %buf284 : Tensor "f32[1, 49, 1, 3][147, 1, 147, 49]cuda:0" = PlaceHolder[target=buf284]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %clone_19 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_96,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_19, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_98,%buf286
triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 4},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 2548, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 3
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
    tmp0 = tl.load(in_ptr0 + (x0 + 49*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 49*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 49*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/pl/cplila4t7zwcehxjkiukcg5hv4lnzfhrqnvyha2ugvktv6w2ytsw.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_157 => add_126, add_127, clone_19, mul_149, mul_150, rsqrt_43, sub_43, var_mean_17
# Graph fragment:
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_125]
#   %getitem_98 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_98]
#   %buf286 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf286]
#   %arg242_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %arg243_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg243_1]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %clone_19 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_96,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_43 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_19, %getitem_98), kwargs = {})
#   %add_126 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_97, 1e-05), kwargs = {})
#   %rsqrt_43 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_126,), kwargs = {})
#   %mul_149 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %rsqrt_43), kwargs = {})
#   %mul_150 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_149, %arg242_1), kwargs = {})
#   %add_127 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_150, %arg243_1), kwargs = {})
#   return %add_127
triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 62720, 'x': 128392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 49
    xnumel = 320
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 49*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 320.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 320*y0), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/54/c54ftmmbipnfct6dzp2b7dctopiiybnr3ysmdzje23xjxb46pysh.py
# Topologically Sorted Source Nodes: [x_158, x_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_158 => add_tensor_4, view_126
#   x_159 => add_128, erf_21, mul_151, mul_152, mul_153
# Graph fragment:
#   %arg245_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg245_1]
#   %mm_default_4 : Tensor "f32[49, 1280][1280, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %add_tensor_4 : Tensor "f32[49, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg245_1, %mm_default_4), kwargs = {})
#   %view_126 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 49, 1280]), kwargs = {})
#   %mul_151 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_126, 0.5), kwargs = {})
#   %mul_152 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_126, 0.7071067811865476), kwargs = {})
#   %erf_21 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_152,), kwargs = {})
#   %add_128 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_21, 1), kwargs = {})
#   %mul_153 : Tensor "f32[1, 49, 1280][62720, 1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_151, %add_128), kwargs = {})
#   return %mul_153
triton_poi_fused__unsafe_view_addmm_gelu_48 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_48', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 757760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_48(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1280)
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


# kernel path: /workspace/work/survey/cache/h3/ch37cy4pnov4sxcdkivxihmb4avrjpwgs7dxrgo5basfgzu44caj.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   input_61 => view_129
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_161 => add_tensor_3, view_128
#   x_163 => add_129
#   x_164 => view_130
#   x_165 => clone_20, var_mean_18
# Graph fragment:
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_125]
#   %arg247_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %mm_default_3 : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg247_1, %mm_default_3), kwargs = {})
#   %view_128 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 49, 320]), kwargs = {})
#   %add_129 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_96, %view_128), kwargs = {})
#   %view_129 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_129, [1, 7, 7, 320]), kwargs = {})
#   %view_130 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_129, [1, 49, 320]), kwargs = {})
#   %clone_20 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_130,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_20, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf292,%buf293,%buf294
triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_49 = async_compile.triton('triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'y': 64, 'x': 4, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'y': 62720, 'x': 1323, 'r0_': 64000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_49(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    ynumel = 49
    xnumel = 3
    r0_numel = 107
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
    tmp19_mean = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    tmp19_m2 = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    tmp19_weight = tl.zeros([YBLOCK, XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 107*x1).to(tl.int32)
        tmp1 = tl.full([1, 1, 1], 320, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (y0 + 49*r0_2 + 5243*x1), r0_mask & tmp2 & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp4 = tl.load(in_ptr1 + (tl.broadcast_to(r0_2 + 107*x1, [YBLOCK, XBLOCK, R0_BLOCK])), r0_mask & tmp2 & xmask & ymask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_2 + 107*x1 + 320*y0), r0_mask & tmp2 & xmask & ymask, eviction_policy='evict_first', other=0.0)
        tmp6 = tmp4 + tmp5
        tmp7 = tmp3 + tmp6
        tmp8 = tl.full(tmp7.shape, 0, tmp7.dtype)
        tmp9 = tl.where(tmp2, tmp7, tmp8)
        tmp10 = tl.full([1, 1, 1], 0.0, tl.float32)
        tmp11 = tl.full(tmp10.shape, 0, tmp10.dtype)
        tmp12 = tl.where(tmp2, tmp10, tmp11)
        tmp13 = tl.full([1, 1, 1], 1.0, tl.float32)
        tmp14 = tl.full(tmp13.shape, 0, tmp13.dtype)
        tmp15 = tl.where(tmp2, tmp13, tmp14)
        tmp16 = tl.broadcast_to(tmp9, [YBLOCK, XBLOCK, R0_BLOCK])
        tmp17 = tl.broadcast_to(tmp12, [YBLOCK, XBLOCK, R0_BLOCK])
        tmp18 = tl.broadcast_to(tmp15, [YBLOCK, XBLOCK, R0_BLOCK])
        tmp19_mean_next, tmp19_m2_next, tmp19_weight_next = triton_helpers.welford_combine(
            tmp19_mean, tmp19_m2, tmp19_weight,
            tmp16, tmp17, tmp18
        )
        tmp19_mean = tl.where(r0_mask & xmask & ymask, tmp19_mean_next, tmp19_mean)
        tmp19_m2 = tl.where(r0_mask & xmask & ymask, tmp19_m2_next, tmp19_m2)
        tmp19_weight = tl.where(r0_mask & xmask & ymask, tmp19_weight_next, tmp19_weight)
    tmp20, tmp21, tmp22 = triton_helpers.welford(tmp19_mean, tmp19_m2, tmp19_weight, 2)
    tmp19 = tmp20[:, :, None]
    tmp23 = tmp21[:, :, None]
    tmp24 = tmp22[:, :, None]
    tl.store(out_ptr0 + (x1 + 3*y0), tmp19, xmask & ymask)
    tl.store(out_ptr1 + (x1 + 3*y0), tmp23, xmask & ymask)
    tl.store(out_ptr2 + (x1 + 3*y0), tmp24, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ay/cayup5iyqi3sfs2msrpnsq5kijdokkhjhw4aukdi24tat2rwhnvn.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   input_61 => view_129
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_161 => add_tensor_3, view_128
#   x_163 => add_129
#   x_164 => view_130
#   x_165 => add_130, add_131, clone_20, mul_154, mul_155, rsqrt_44, sub_44, var_mean_18
# Graph fragment:
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_125]
#   %arg247_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %mm_default_3 : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %getitem_100 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_100]
#   %buf296 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf296]
#   %arg249_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg249_1]
#   %arg250_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg247_1, %mm_default_3), kwargs = {})
#   %view_128 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 49, 320]), kwargs = {})
#   %add_129 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_96, %view_128), kwargs = {})
#   %view_129 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_129, [1, 7, 7, 320]), kwargs = {})
#   %view_130 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_129, [1, 49, 320]), kwargs = {})
#   %clone_20 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_130,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_20, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_20, %getitem_100), kwargs = {})
#   %add_130 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_99, 1e-05), kwargs = {})
#   %rsqrt_44 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_130,), kwargs = {})
#   %mul_154 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_44), kwargs = {})
#   %mul_155 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_154, %arg249_1), kwargs = {})
#   %add_131 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_155, %arg250_1), kwargs = {})
#   return %add_131
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_50 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_50', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 62720, 'x': 192392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_50(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 49
    xnumel = 320
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 49*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x1 + 320*y0), xmask & ymask)
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp16 = tl.load(in_ptr6 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp6 = tmp4 - tmp5
    tmp8 = tl.full([1, 1], 320.0, tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.full([1, 1], 1e-05, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tmp6 * tmp12
    tmp15 = tmp13 * tmp14
    tmp17 = tmp15 + tmp16
    tl.store(out_ptr0 + (x1 + 320*y0), tmp17, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jp/cjp6e4z3xuyygmaju3u6mgf6nlirv2vyn7n7vzbduoerdf6yf6wl.py
# Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_168, x_169, x_170], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   input_60 => add_124, add_125, mul_147, mul_148, rsqrt_42, sub_42, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   input_61 => view_129
#   reshape_28 => view_124
#   x_156 => permute_96
#   x_161 => add_tensor_3, view_128
#   x_163 => add_129
#   x_168 => add_tensor_2, view_136
#   x_169 => view_137
#   x_170 => add_132
# Graph fragment:
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_125]
#   %arg247_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %mm_default_3 : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %arg254_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg254_1]
#   %mm_default_2 : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %unsqueeze_200 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_201), kwargs = {})
#   %add_124 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg239_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_207), kwargs = {})
#   %view_124 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_125, [1, 320, 49]), kwargs = {})
#   %permute_96 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_124, [0, 2, 1]), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg247_1, %mm_default_3), kwargs = {})
#   %view_128 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 49, 320]), kwargs = {})
#   %add_129 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_96, %view_128), kwargs = {})
#   %view_129 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_129, [1, 7, 7, 320]), kwargs = {})
#   %add_tensor_2 : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg254_1, %mm_default_2), kwargs = {})
#   %view_136 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [1, 49, 320]), kwargs = {})
#   %view_137 : Tensor "f32[1, 7, 7, 320][15680, 2240, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_136, [1, 7, 7, 320]), kwargs = {})
#   %add_132 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_129, %view_137), kwargs = {})
#   return %add_132
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_51 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 512}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 62720, 'x': 253440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 49
    xnumel = 320
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 49*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x1 + 320*y0), xmask & ymask)
    tmp5 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x1 + 320*y0), xmask & ymask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x1 + 320*y0), tmp8, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/br/cbrp2zkt64fesvu6h2svfwwmurgegx5olqegwjqfasvlryebwkcy.py
# Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_177, x_179, input_64, x_180, x_181], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.mean]
# Source node to ATen node mapping:
#   input_63 => add_133, add_134, mul_156, mul_157, rsqrt_45, sub_45, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215
#   input_64 => view_143
#   reshape_31 => view_138
#   x_172 => permute_106
#   x_177 => add_tensor, view_142
#   x_179 => add_138
#   x_180 => permute_109
#   x_181 => mean
# Graph fragment:
#   %add_134 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0" = PlaceHolder[target=add_134]
#   %arg265_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg265_1]
#   %mm_default : Tensor "f32[49, 320][320, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %unsqueeze_208 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg256_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %sub_45 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_209), kwargs = {})
#   %add_133 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg257_1, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_133,), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_45, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %mul_156 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %unsqueeze_211), kwargs = {})
#   %unsqueeze_212 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg258_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %mul_157 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_156, %unsqueeze_213), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg259_1, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %add_134 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_157, %unsqueeze_215), kwargs = {})
#   %view_138 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_134, [1, 320, 49]), kwargs = {})
#   %permute_106 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_138, [0, 2, 1]), kwargs = {})
#   %add_tensor : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg265_1, %mm_default), kwargs = {})
#   %view_142 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 49, 320]), kwargs = {})
#   %add_138 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_106, %view_142), kwargs = {})
#   %view_143 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_138, [1, 7, 7, 320]), kwargs = {})
#   %permute_109 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_143, [0, 3, 1, 2]), kwargs = {})
#   %mean : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%permute_109, [-1, -2], True), kwargs = {})
#   return %buf320
triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_permute_transpose_view_52 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_permute_transpose_view_52', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_permute_transpose_view_52', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 66560, 'r0_': 62720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_permute_transpose_view_52(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 320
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 49*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0 + 320*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xn/cxnm7szimpwggmj65snklv4uc5xorkjzzmwvofptr77iorpe3phm.py
# Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_177, x_179, input_64, x_180, x_181, x_182, x_183], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.mean, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_63 => add_133, add_134, mul_156, mul_157, rsqrt_45, sub_45, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215
#   input_64 => view_143
#   reshape_31 => view_138
#   x_172 => permute_106
#   x_177 => add_tensor, view_142
#   x_179 => add_138
#   x_180 => permute_109
#   x_181 => mean
#   x_182 => permute_110
#   x_183 => add_139, add_140, mul_163, mul_164, rsqrt_47, sub_47, var_mean_20
# Graph fragment:
#   %buf320 : Tensor "f32[1, 320, 1, 1][320, 1, 320, 320]cuda:0" = PlaceHolder[target=buf320]
#   %getitem_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_111]
#   %buf322 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf322]
#   %arg266_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg266_1]
#   %arg267_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg267_1]
#   %unsqueeze_208 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg256_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %sub_45 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_209), kwargs = {})
#   %add_133 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg257_1, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_133,), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_45, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %mul_156 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %unsqueeze_211), kwargs = {})
#   %unsqueeze_212 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg258_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %mul_157 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_156, %unsqueeze_213), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg259_1, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %add_134 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_157, %unsqueeze_215), kwargs = {})
#   %view_138 : Tensor "f32[1, 320, 49][15680, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_134, [1, 320, 49]), kwargs = {})
#   %permute_106 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_138, [0, 2, 1]), kwargs = {})
#   %add_tensor : Tensor "f32[49, 320][320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg265_1, %mm_default), kwargs = {})
#   %view_142 : Tensor "f32[1, 49, 320][15680, 320, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 49, 320]), kwargs = {})
#   %add_138 : Tensor "f32[1, 49, 320][15680, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_106, %view_142), kwargs = {})
#   %view_143 : Tensor "f32[1, 7, 7, 320][15680, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_138, [1, 7, 7, 320]), kwargs = {})
#   %permute_109 : Tensor "f32[1, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_143, [0, 3, 1, 2]), kwargs = {})
#   %mean : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%permute_109, [-1, -2], True), kwargs = {})
#   %permute_110 : Tensor "f32[1, 1, 1, 320][320, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%mean, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_110, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_47 : Tensor "f32[1, 1, 1, 320][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_110, %getitem_111), kwargs = {})
#   %add_139 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_110, 1e-05), kwargs = {})
#   %rsqrt_47 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_139,), kwargs = {})
#   %mul_163 : Tensor "f32[1, 1, 1, 320][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %rsqrt_47), kwargs = {})
#   %mul_164 : Tensor "f32[1, 1, 1, 320][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_163, %arg266_1), kwargs = {})
#   %add_140 : Tensor "f32[1, 1, 1, 320][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_164, %arg267_1), kwargs = {})
#   return %getitem_111,%buf322,%add_140
triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_native_layer_norm_permute_transpose_view_53 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_native_layer_norm_permute_transpose_view_53', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_native_layer_norm_permute_transpose_view_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 6400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_native_layer_norm_permute_transpose_view_53(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 320
    R0_BLOCK: tl.constexpr = 512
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
    tmp0 = tl.load(in_out_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp25 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 320, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 320.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp28, r0_mask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1 = args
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
            buf4 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [input_2, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_2.run(buf4, arg2_1, arg3_1, arg4_1, arg5_1, 401408, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (64, 32, 3, 3), (288, 9, 3, 1), 'input')
            buf5 = empty_strided_cuda((64, 32, 3, 3), (288, 1, 96, 32), torch.float32)
            # Topologically Sorted Source Nodes: [x, input_3], Original ATen: [aten.gelu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_3.run(arg6_1, buf5, 2048, 9, stream=raw_stream0)
            del arg6_1
            # Topologically Sorted Source Nodes: [x, input_3], Original ATen: [aten.gelu, aten.convolution]
            buf6 = extern_kernels.convolution(buf4, buf5, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf6, (1, 64, 56, 56), (200704, 1, 3584, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf4
            del buf5
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf7 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_4.run(buf7, arg7_1, arg8_1, arg9_1, arg10_1, 200704, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            assert_size_stride(arg11_1, (256, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten.convolution]
            buf8 = extern_kernels.convolution(buf7, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf8, (1, 256, 56, 56), (802816, 1, 14336, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf9 = buf8; del buf8  # reuse
            buf10 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [input_6, x_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_5.run(buf10, arg12_1, arg13_1, arg14_1, arg15_1, 802816, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            assert_size_stride(arg16_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_1, input_7], Original ATen: [aten.gelu, aten.convolution]
            buf11 = extern_kernels.convolution(buf10, arg16_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf11, (1, 256, 56, 56), (802816, 1, 14336, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg16_1
            del buf10
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf12 = buf11; del buf11  # reuse
            buf13 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_8, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_5.run(buf13, arg17_1, arg18_1, arg19_1, arg20_1, 802816, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            assert_size_stride(arg21_1, (64, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_2, input_9], Original ATen: [aten.gelu, aten.convolution]
            buf14 = extern_kernels.convolution(buf13, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 64, 56, 56), (200704, 1, 3584, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf13
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1, arg25_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            buf16 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [input_10, x_3, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6.run(buf16, arg22_1, arg23_1, arg24_1, arg25_1, buf7, 200704, stream=raw_stream0)
            del arg22_1
            del arg23_1
            del arg24_1
            del arg25_1
            del buf7
            assert_size_stride(arg26_1, (256, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_4, input_11], Original ATen: [aten.gelu, aten.convolution]
            buf17 = extern_kernels.convolution(buf16, arg26_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf17, (1, 256, 56, 56), (802816, 1, 14336, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg26_1
            assert_size_stride_grouped((arg27_1, arg28_1, arg29_1, arg30_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf18 = buf17; del buf17  # reuse
            buf19 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [input_12, x_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_5.run(buf19, arg27_1, arg28_1, arg29_1, arg30_1, 802816, stream=raw_stream0)
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            assert_size_stride(arg31_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_5, input_13], Original ATen: [aten.gelu, aten.convolution]
            buf20 = extern_kernels.convolution(buf19, arg31_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf20, (1, 256, 56, 56), (802816, 1, 14336, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            del buf19
            assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf21 = buf20; del buf20  # reuse
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_14, x_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_5.run(buf22, arg32_1, arg33_1, arg34_1, arg35_1, 802816, stream=raw_stream0)
            del arg32_1
            del arg33_1
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (64, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_6, input_15], Original ATen: [aten.gelu, aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg36_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 64, 56, 56), (200704, 1, 3584, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            del buf22
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = buf23; del buf23  # reuse
            buf25 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_16, x_7, x_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_gelu_6.run(buf25, arg37_1, arg38_1, arg39_1, arg40_1, buf16, 200704, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            del arg40_1
            del buf16
            assert_size_stride(arg41_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_8, input_17], Original ATen: [aten.gelu, aten.convolution]
            buf26 = extern_kernels.convolution(buf25, arg41_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf26, (1, 128, 56, 56), (401408, 1, 7168, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            del buf25
            assert_size_stride_grouped((arg42_1, arg43_1, arg44_1, arg45_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = buf26; del buf26  # reuse
            buf28 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [input_18, x_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_7.run(buf28, arg42_1, arg43_1, arg44_1, arg45_1, 401408, stream=raw_stream0)
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            assert_size_stride(arg46_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_9, input_19], Original ATen: [aten.gelu, aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg46_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf29, (1, 128, 28, 28), (100352, 1, 3584, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1, arg50_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            buf31 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [input_20, x_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_8.run(buf31, arg47_1, arg48_1, arg49_1, arg50_1, 100352, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            assert_size_stride(arg51_1, (128, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_10, input_21], Original ATen: [aten.gelu, aten.convolution]
            buf32 = extern_kernels.convolution(buf31, arg51_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf32, (1, 128, 28, 28), (100352, 1, 3584, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = reinterpret_tensor(buf31, (1, 28, 28, 128), (100352, 1, 3584, 28), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_22, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_permute_9.run(buf32, arg52_1, arg53_1, arg54_1, arg55_1, buf33, 28, 3584, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride_grouped((arg57_1, arg58_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf37 = reinterpret_tensor(buf32, (16, 49, 128), (6272, 128, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [view, transpose, x_12, x_13], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_native_layer_norm_transpose_view_10.run(buf33, arg57_1, arg58_1, buf37, 784, 128, stream=raw_stream0)
            del arg57_1
            del arg58_1
            assert_size_stride_grouped((arg60_1, arg59_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf38 = empty_strided_cuda((784, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [view, transpose, x_12, x_13, qkv], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg60_1, reinterpret_tensor(buf37, (784, 128), (128, 1), 0), reinterpret_tensor(arg59_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf38)
            del arg59_1
            del arg60_1
            assert_size_stride(arg56_1, (4, 49, 49), (2401, 49, 1), 'input')
            buf39 = empty_strided_cuda((1, 4, 49, 49), (0, 2744, 56, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv, view_1, split, q_1, k_1, v_1, x_14], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11.run(arg56_1, buf39, 9604, stream=raw_stream0)
            del arg56_1
            # Topologically Sorted Source Nodes: [qkv, view_1, split, q_1, k_1, v_1, x_14], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf40 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf38, (16, 4, 49, 32), (18816, 96, 384, 1), 0), reinterpret_tensor(buf38, (16, 4, 49, 32), (18816, 96, 384, 1), 32), reinterpret_tensor(buf38, (16, 4, 49, 32), (18816, 96, 384, 1), 64), reinterpret_tensor(buf39, (16, 4, 49, 49), (0, 2744, 56, 1), 0), False)
            buf41 = buf40[0]
            assert_tensor_metadata(buf41, (16, 4, 49, 32), (6272, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf41, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf40
            assert_size_stride(arg61_1, (128, 128), (128, 1), 'input')
            buf45 = reinterpret_tensor(buf37, (784, 128), (128, 1), 0); del buf37  # reuse
            # Topologically Sorted Source Nodes: [transpose_1, x_15, x_16], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (784, 128), (128, 1), 0), reinterpret_tensor(arg61_1, (128, 128), (1, 128), 0), out=buf45)
            del arg61_1
            assert_size_stride(arg62_1, (128, ), (1, ), 'input')
            buf46 = reinterpret_tensor(buf41, (1, 28, 28, 128), (100352, 3584, 128, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [x_16, view_2, transpose_2, x_17, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_transpose_view_12.run(buf33, arg62_1, buf45, buf46, 28, 3584, stream=raw_stream0)
            del arg62_1
            del buf33
            assert_size_stride(arg63_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_16, view_2, transpose_2, x_17, x_18, x_19, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.transpose, aten.clone, aten.add, aten.permute, aten.convolution]
            buf47 = extern_kernels.convolution(reinterpret_tensor(buf46, (1, 128, 28, 28), (0, 1, 3584, 128), 0), arg63_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf47, (1, 128, 28, 28), (100352, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg63_1
            assert_size_stride_grouped((arg64_1, arg65_1, arg66_1, arg67_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_13.run(buf48, arg64_1, arg65_1, arg66_1, arg67_1, 100352, stream=raw_stream0)
            del arg64_1
            del arg65_1
            del arg66_1
            del arg67_1
            assert_size_stride_grouped((arg68_1, arg69_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf52 = reinterpret_tensor(buf46, (1, 784, 128), (100352, 128, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14.run(buf48, arg68_1, arg69_1, buf52, 784, 128, stream=raw_stream0)
            del arg68_1
            del arg69_1
            assert_size_stride(arg70_1, (512, 128), (128, 1), 'input')
            buf53 = reinterpret_tensor(buf28, (784, 512), (512, 1), 0); del buf28  # reuse
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_21, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf52, (784, 128), (128, 1), 0), reinterpret_tensor(arg70_1, (128, 512), (1, 128), 0), out=buf53)
            del arg70_1
            assert_size_stride(arg71_1, (512, ), (1, ), 'input')
            buf54 = reinterpret_tensor(buf53, (1, 784, 512), (401408, 512, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf54, arg71_1, 401408, stream=raw_stream0)
            del arg71_1
            assert_size_stride(arg72_1, (128, 512), (512, 1), 'input')
            buf55 = reinterpret_tensor(buf52, (784, 128), (128, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_23, x_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf54, (784, 512), (512, 1), 0), reinterpret_tensor(arg72_1, (512, 128), (1, 512), 0), out=buf55)
            del arg72_1
            assert_size_stride_grouped((arg73_1, arg75_1, arg76_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf59 = reinterpret_tensor(buf45, (16, 49, 128), (6272, 128, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, view_4, transpose_4, x_28, x_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_16.run(buf48, arg73_1, buf55, arg75_1, arg76_1, buf59, 784, 128, stream=raw_stream0)
            del arg75_1
            del arg76_1
            assert_size_stride_grouped((arg78_1, arg77_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf60 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, view_4, transpose_4, x_28, x_29, qkv_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg78_1, reinterpret_tensor(buf59, (784, 128), (128, 1), 0), reinterpret_tensor(arg77_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf60)
            del arg77_1
            del arg78_1
            assert_size_stride(arg74_1, (4, 49, 49), (2401, 49, 1), 'input')
            buf61 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [qkv_1, view_5, split_1, q_3, k_3, v_3, x_30], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_11.run(arg74_1, buf61, 9604, stream=raw_stream0)
            del arg74_1
            # Topologically Sorted Source Nodes: [qkv_1, view_5, split_1, q_3, k_3, v_3, x_30], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf62 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf60, (16, 4, 49, 32), (18816, 96, 384, 1), 0), reinterpret_tensor(buf60, (16, 4, 49, 32), (18816, 96, 384, 1), 32), reinterpret_tensor(buf60, (16, 4, 49, 32), (18816, 96, 384, 1), 64), reinterpret_tensor(buf61, (16, 4, 49, 49), (0, 2744, 56, 1), 0), False)
            del buf60
            del buf61
            buf63 = buf62[0]
            assert_tensor_metadata(buf63, (16, 4, 49, 32), (6272, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf63, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf62
            assert_size_stride(arg79_1, (128, 128), (128, 1), 'input')
            buf67 = reinterpret_tensor(buf59, (784, 128), (128, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [transpose_5, x_31, x_32], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf63, (784, 128), (128, 1), 0), reinterpret_tensor(arg79_1, (128, 128), (1, 128), 0), out=buf67)
            del arg79_1
            del buf63
            assert_size_stride(arg80_1, (128, ), (1, ), 'input')
            buf68 = reinterpret_tensor(buf55, (1, 28, 28, 128), (100352, 3584, 128, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, x_32, view_6, transpose_6, x_33, x_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_clone_transpose_view_17.run(buf68, buf48, arg73_1, arg80_1, buf67, 784, 128, stream=raw_stream0)
            del arg73_1
            del arg80_1
            del buf48
            del buf67
            assert_size_stride(arg81_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_24, reshape_3, x_20, x_25, x_27, input_25, x_32, view_6, transpose_6, x_33, x_34, x_35, input_26], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.clone, aten.permute, aten.convolution]
            buf69 = extern_kernels.convolution(reinterpret_tensor(buf68, (1, 128, 28, 28), (0, 1, 3584, 128), 0), arg81_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf69, (1, 128, 28, 28), (100352, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg81_1
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1, arg85_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [input_27], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_13.run(buf70, arg82_1, arg83_1, arg84_1, arg85_1, 100352, stream=raw_stream0)
            del arg82_1
            del arg83_1
            del arg84_1
            del arg85_1
            assert_size_stride_grouped((arg86_1, arg87_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf74 = reinterpret_tensor(buf68, (1, 784, 128), (100352, 128, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_27, reshape_7, x_36, x_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_14.run(buf70, arg86_1, arg87_1, buf74, 784, 128, stream=raw_stream0)
            del arg86_1
            del arg87_1
            assert_size_stride(arg88_1, (512, 128), (128, 1), 'input')
            buf75 = reinterpret_tensor(buf54, (784, 512), (512, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_27, reshape_7, x_36, x_37, x_38], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf74, (784, 128), (128, 1), 0), reinterpret_tensor(arg88_1, (128, 512), (1, 128), 0), out=buf75)
            del arg88_1
            assert_size_stride(arg89_1, (512, ), (1, ), 'input')
            buf76 = reinterpret_tensor(buf75, (1, 784, 512), (401408, 512, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf76, arg89_1, 401408, stream=raw_stream0)
            del arg89_1
            assert_size_stride(arg90_1, (128, 512), (512, 1), 'input')
            buf77 = reinterpret_tensor(buf74, (784, 128), (128, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39, x_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf76, (784, 512), (512, 1), 0), reinterpret_tensor(arg90_1, (512, 128), (1, 512), 0), out=buf77)
            del arg90_1
            del buf76
            assert_size_stride(arg91_1, (128, ), (1, ), 'input')
            buf78 = reinterpret_tensor(buf77, (1, 784, 128), (100352, 128, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [input_27, reshape_7, x_36, x_41, x_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_18.run(buf78, buf70, arg91_1, 784, 128, stream=raw_stream0)
            del arg91_1
            del buf70
            assert_size_stride(arg92_1, (160, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, reshape_7, x_36, x_41, x_43, input_28, x_44, input_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf79 = extern_kernels.convolution(reinterpret_tensor(buf78, (1, 128, 28, 28), (0, 1, 3584, 128), 0), arg92_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 160, 28, 28), (125440, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg92_1
            del buf78
            assert_size_stride_grouped((arg93_1, arg94_1, arg95_1, arg96_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf80 = empty_strided_cuda((1, 160, 28, 28), (125440, 1, 4480, 160), torch.float32)
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [input_30, x_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_19.run(buf81, buf79, arg93_1, arg94_1, arg95_1, arg96_1, 784, 160, stream=raw_stream0)
            del arg93_1
            del arg94_1
            del arg95_1
            del arg96_1
            del buf79
            assert_size_stride(arg97_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_45, input_31], Original ATen: [aten.gelu, aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg97_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf82, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg97_1
            assert_size_stride_grouped((arg98_1, arg99_1, arg100_1, arg101_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = buf82; del buf82  # reuse
            buf84 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [input_32, x_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_20.run(buf84, arg98_1, arg99_1, arg100_1, arg101_1, 31360, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg102_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_46, input_33], Original ATen: [aten.gelu, aten.convolution]
            buf85 = extern_kernels.convolution(buf84, arg102_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf85, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg102_1
            assert_size_stride_grouped((arg103_1, arg104_1, arg105_1, arg106_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf86 = reinterpret_tensor(buf84, (1, 14, 14, 160), (31360, 1, 2240, 14), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_34, x_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_permute_21.run(buf85, arg103_1, arg104_1, arg105_1, arg106_1, buf86, 14, 2240, stream=raw_stream0)
            del arg103_1
            del arg104_1
            del arg105_1
            del arg106_1
            buf87 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            buf88 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            buf89 = empty_strided_cuda((1, 196, 1, 2), (392, 2, 392, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_view_22.run(buf86, buf87, buf88, buf89, 392, 80, stream=raw_stream0)
            buf90 = empty_strided_cuda((1, 196, 1), (196, 1, 196), torch.float32)
            buf91 = empty_strided_cuda((1, 196, 1), (196, 1, 196), torch.float32)
            # Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf87, buf88, buf89, buf90, buf91, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg108_1, arg109_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf93 = reinterpret_tensor(buf85, (1, 196, 160), (31360, 160, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_native_layer_norm_view_24.run(buf86, buf90, buf91, arg108_1, arg109_1, buf93, 14, 14, 160, stream=raw_stream0)
            del arg108_1
            del arg109_1
            assert_size_stride_grouped((arg111_1, arg110_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf94 = empty_strided_cuda((196, 480), (480, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_48, x_49, qkv_2], Original ATen: [aten.view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg111_1, reinterpret_tensor(buf93, (196, 160), (160, 1), 0), reinterpret_tensor(arg110_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf94)
            del arg110_1
            del arg111_1
            assert_size_stride(arg107_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf95 = empty_strided_cuda((1, 5, 196, 196), (196000, 39200, 200, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_2, view_8, split_2, q_5, k_5, v_5, x_50], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg107_1, buf95, 192080, stream=raw_stream0)
            del arg107_1
            # Topologically Sorted Source Nodes: [qkv_2, view_8, split_2, q_5, k_5, v_5, x_50], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf96 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf94, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf94, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf94, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf95, False)
            buf97 = buf96[0]
            assert_tensor_metadata(buf97, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf97, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf96
            assert_size_stride(arg112_1, (160, 160), (160, 1), 'input')
            buf101 = reinterpret_tensor(buf93, (196, 160), (160, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [transpose_8, x_51, x_52], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf97, (196, 160), (160, 1), 0), reinterpret_tensor(arg112_1, (160, 160), (1, 160), 0), out=buf101)
            del arg112_1
            del buf97
            assert_size_stride(arg113_1, (160, ), (1, ), 'input')
            buf102 = reinterpret_tensor(buf101, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [x_52, x_53, x_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_view_26.run(buf102, buf86, arg113_1, 14, 2240, stream=raw_stream0)
            del arg113_1
            assert_size_stride(arg114_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_52, x_53, x_54, x_55, input_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add, aten.permute, aten.convolution]
            buf103 = extern_kernels.convolution(reinterpret_tensor(buf102, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg114_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf103, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg114_1
            assert_size_stride_grouped((arg115_1, arg116_1, arg117_1, arg118_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf104 = buf103; del buf103  # reuse
            # Topologically Sorted Source Nodes: [input_36], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf104, arg115_1, arg116_1, arg117_1, arg118_1, 31360, stream=raw_stream0)
            del arg115_1
            del arg116_1
            del arg117_1
            del arg118_1
            buf105 = reinterpret_tensor(buf89, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf89  # reuse
            buf106 = reinterpret_tensor(buf88, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf88  # reuse
            buf107 = reinterpret_tensor(buf87, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf104, buf105, buf106, buf107, 392, 80, stream=raw_stream0)
            buf108 = buf91; del buf91  # reuse
            buf109 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf105, buf106, buf107, buf108, buf109, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg119_1, arg120_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf111 = reinterpret_tensor(buf102, (1, 196, 160), (31360, 160, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf104, buf108, buf109, arg119_1, arg120_1, buf111, 196, 160, stream=raw_stream0)
            del arg119_1
            del arg120_1
            assert_size_stride(arg121_1, (640, 160), (160, 1), 'input')
            buf112 = reinterpret_tensor(buf81, (196, 640), (640, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_57, x_58], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf111, (196, 160), (160, 1), 0), reinterpret_tensor(arg121_1, (160, 640), (1, 160), 0), out=buf112)
            del arg121_1
            assert_size_stride(arg122_1, (640, ), (1, ), 'input')
            buf113 = reinterpret_tensor(buf112, (1, 196, 640), (125440, 640, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf113, arg122_1, 125440, stream=raw_stream0)
            del arg122_1
            assert_size_stride(arg123_1, (160, 640), (640, 1), 'input')
            buf114 = reinterpret_tensor(buf111, (196, 160), (160, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59, x_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf113, (196, 640), (640, 1), 0), reinterpret_tensor(arg123_1, (640, 160), (1, 640), 0), out=buf114)
            del arg123_1
            assert_size_stride(arg124_1, (160, ), (1, ), 'input')
            buf115 = reinterpret_tensor(buf107, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf107  # reuse
            buf116 = reinterpret_tensor(buf106, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf106  # reuse
            buf117 = reinterpret_tensor(buf105, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32.run(buf104, arg124_1, buf114, buf115, buf116, buf117, 196, 2, 80, stream=raw_stream0)
            buf118 = buf109; del buf109  # reuse
            buf119 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf115, buf116, buf117, buf118, buf119, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg126_1, arg127_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf121 = reinterpret_tensor(buf86, (1, 196, 160), (31360, 160, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33.run(buf104, arg124_1, buf114, buf118, buf119, arg126_1, arg127_1, buf121, 196, 160, stream=raw_stream0)
            del arg126_1
            del arg127_1
            assert_size_stride_grouped((arg129_1, arg128_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf122 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_64, x_65, qkv_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg129_1, reinterpret_tensor(buf121, (196, 160), (160, 1), 0), reinterpret_tensor(arg128_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf122)
            del arg128_1
            del arg129_1
            assert_size_stride(arg125_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf123 = buf95; del buf95  # reuse
            # Topologically Sorted Source Nodes: [qkv_3, view_11, split_3, q_7, k_7, v_7, x_66], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg125_1, buf123, 192080, stream=raw_stream0)
            del arg125_1
            # Topologically Sorted Source Nodes: [qkv_3, view_11, split_3, q_7, k_7, v_7, x_66], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf124 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf122, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf122, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf122, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf123, False)
            buf125 = buf124[0]
            assert_tensor_metadata(buf125, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf125, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf124
            assert_size_stride(arg130_1, (160, 160), (160, 1), 'input')
            buf129 = reinterpret_tensor(buf121, (196, 160), (160, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [transpose_10, x_67, x_68], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf125, (196, 160), (160, 1), 0), reinterpret_tensor(arg130_1, (160, 160), (1, 160), 0), out=buf129)
            del arg130_1
            del buf125
            assert_size_stride(arg131_1, (160, ), (1, ), 'input')
            buf130 = reinterpret_tensor(buf114, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_68, x_69, x_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34.run(buf130, buf104, arg124_1, arg131_1, buf129, 196, 160, stream=raw_stream0)
            del arg124_1
            del arg131_1
            del buf104
            assert_size_stride(arg132_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_36, reshape_10, x_56, x_61, x_63, input_37, x_68, x_69, x_70, x_71, input_38], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf131 = extern_kernels.convolution(reinterpret_tensor(buf130, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg132_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf131, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg132_1
            assert_size_stride_grouped((arg133_1, arg134_1, arg135_1, arg136_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_39], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf132, arg133_1, arg134_1, arg135_1, arg136_1, 31360, stream=raw_stream0)
            del arg133_1
            del arg134_1
            del arg135_1
            del arg136_1
            buf133 = reinterpret_tensor(buf117, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf117  # reuse
            buf134 = reinterpret_tensor(buf116, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf116  # reuse
            buf135 = reinterpret_tensor(buf115, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf132, buf133, buf134, buf135, 392, 80, stream=raw_stream0)
            buf136 = buf119; del buf119  # reuse
            buf137 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf133, buf134, buf135, buf136, buf137, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg137_1, arg138_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf139 = reinterpret_tensor(buf130, (1, 196, 160), (31360, 160, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf132, buf136, buf137, arg137_1, arg138_1, buf139, 196, 160, stream=raw_stream0)
            del arg137_1
            del arg138_1
            assert_size_stride(arg139_1, (640, 160), (160, 1), 'input')
            buf140 = reinterpret_tensor(buf113, (196, 640), (640, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_73, x_74], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf139, (196, 160), (160, 1), 0), reinterpret_tensor(arg139_1, (160, 640), (1, 160), 0), out=buf140)
            del arg139_1
            assert_size_stride(arg140_1, (640, ), (1, ), 'input')
            buf141 = reinterpret_tensor(buf140, (1, 196, 640), (125440, 640, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf141, arg140_1, 125440, stream=raw_stream0)
            del arg140_1
            assert_size_stride(arg141_1, (160, 640), (640, 1), 'input')
            buf142 = reinterpret_tensor(buf139, (196, 160), (160, 1), 0); del buf139  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75, x_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf141, (196, 640), (640, 1), 0), reinterpret_tensor(arg141_1, (640, 160), (1, 640), 0), out=buf142)
            del arg141_1
            assert_size_stride(arg142_1, (160, ), (1, ), 'input')
            buf143 = reinterpret_tensor(buf135, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf135  # reuse
            buf144 = reinterpret_tensor(buf134, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf134  # reuse
            buf145 = reinterpret_tensor(buf133, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_80, x_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32.run(buf132, arg142_1, buf142, buf143, buf144, buf145, 196, 2, 80, stream=raw_stream0)
            buf146 = buf137; del buf137  # reuse
            buf147 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_80, x_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf143, buf144, buf145, buf146, buf147, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg144_1, arg145_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf149 = reinterpret_tensor(buf129, (1, 196, 160), (31360, 160, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_80, x_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33.run(buf132, arg142_1, buf142, buf146, buf147, arg144_1, arg145_1, buf149, 196, 160, stream=raw_stream0)
            del arg144_1
            del arg145_1
            assert_size_stride_grouped((arg147_1, arg146_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf150 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_80, x_81, qkv_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg147_1, reinterpret_tensor(buf149, (196, 160), (160, 1), 0), reinterpret_tensor(arg146_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf150)
            del arg146_1
            del arg147_1
            assert_size_stride(arg143_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf151 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [qkv_4, view_14, split_4, q_9, k_9, v_9, x_82], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg143_1, buf151, 192080, stream=raw_stream0)
            del arg143_1
            # Topologically Sorted Source Nodes: [qkv_4, view_14, split_4, q_9, k_9, v_9, x_82], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf152 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf150, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf150, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf150, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf151, False)
            buf153 = buf152[0]
            assert_tensor_metadata(buf153, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf153, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf152
            assert_size_stride(arg148_1, (160, 160), (160, 1), 'input')
            buf157 = reinterpret_tensor(buf149, (196, 160), (160, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [transpose_12, x_83, x_84], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf153, (196, 160), (160, 1), 0), reinterpret_tensor(arg148_1, (160, 160), (1, 160), 0), out=buf157)
            del arg148_1
            del buf153
            assert_size_stride(arg149_1, (160, ), (1, ), 'input')
            buf158 = reinterpret_tensor(buf142, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_84, x_85, x_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34.run(buf158, buf132, arg142_1, arg149_1, buf157, 196, 160, stream=raw_stream0)
            del arg142_1
            del arg149_1
            del buf132
            assert_size_stride(arg150_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, reshape_13, x_72, x_77, x_79, input_40, x_84, x_85, x_86, x_87, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf159 = extern_kernels.convolution(reinterpret_tensor(buf158, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg150_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf159, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg150_1
            assert_size_stride_grouped((arg151_1, arg152_1, arg153_1, arg154_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf160 = buf159; del buf159  # reuse
            # Topologically Sorted Source Nodes: [input_42], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf160, arg151_1, arg152_1, arg153_1, arg154_1, 31360, stream=raw_stream0)
            del arg151_1
            del arg152_1
            del arg153_1
            del arg154_1
            buf161 = reinterpret_tensor(buf145, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf145  # reuse
            buf162 = reinterpret_tensor(buf144, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf144  # reuse
            buf163 = reinterpret_tensor(buf143, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf160, buf161, buf162, buf163, 392, 80, stream=raw_stream0)
            buf164 = buf147; del buf147  # reuse
            buf165 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf161, buf162, buf163, buf164, buf165, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg155_1, arg156_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf167 = reinterpret_tensor(buf158, (1, 196, 160), (31360, 160, 1), 0); del buf158  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf160, buf164, buf165, arg155_1, arg156_1, buf167, 196, 160, stream=raw_stream0)
            del arg155_1
            del arg156_1
            assert_size_stride(arg157_1, (640, 160), (160, 1), 'input')
            buf168 = reinterpret_tensor(buf141, (196, 640), (640, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_89, x_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf167, (196, 160), (160, 1), 0), reinterpret_tensor(arg157_1, (160, 640), (1, 160), 0), out=buf168)
            del arg157_1
            assert_size_stride(arg158_1, (640, ), (1, ), 'input')
            buf169 = reinterpret_tensor(buf168, (1, 196, 640), (125440, 640, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [x_90, x_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf169, arg158_1, 125440, stream=raw_stream0)
            del arg158_1
            assert_size_stride(arg159_1, (160, 640), (640, 1), 'input')
            buf170 = reinterpret_tensor(buf167, (196, 160), (160, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [x_90, x_91, x_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf169, (196, 640), (640, 1), 0), reinterpret_tensor(arg159_1, (640, 160), (1, 640), 0), out=buf170)
            del arg159_1
            assert_size_stride(arg160_1, (160, ), (1, ), 'input')
            buf171 = reinterpret_tensor(buf163, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf163  # reuse
            buf172 = reinterpret_tensor(buf162, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf162  # reuse
            buf173 = reinterpret_tensor(buf161, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_96, x_97], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32.run(buf160, arg160_1, buf170, buf171, buf172, buf173, 196, 2, 80, stream=raw_stream0)
            buf174 = buf165; del buf165  # reuse
            buf175 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_96, x_97], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf171, buf172, buf173, buf174, buf175, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg162_1, arg163_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf177 = reinterpret_tensor(buf157, (1, 196, 160), (31360, 160, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_96, x_97], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33.run(buf160, arg160_1, buf170, buf174, buf175, arg162_1, arg163_1, buf177, 196, 160, stream=raw_stream0)
            del arg162_1
            del arg163_1
            assert_size_stride_grouped((arg165_1, arg164_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf178 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_96, x_97, qkv_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg165_1, reinterpret_tensor(buf177, (196, 160), (160, 1), 0), reinterpret_tensor(arg164_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf178)
            del arg164_1
            del arg165_1
            assert_size_stride(arg161_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf179 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [qkv_5, view_17, split_5, q_11, k_11, v_11, x_98], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg161_1, buf179, 192080, stream=raw_stream0)
            del arg161_1
            # Topologically Sorted Source Nodes: [qkv_5, view_17, split_5, q_11, k_11, v_11, x_98], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf180 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf178, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf178, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf178, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf179, False)
            buf181 = buf180[0]
            assert_tensor_metadata(buf181, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf181, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf180
            assert_size_stride(arg166_1, (160, 160), (160, 1), 'input')
            buf185 = reinterpret_tensor(buf177, (196, 160), (160, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [transpose_14, x_99, x_100], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf181, (196, 160), (160, 1), 0), reinterpret_tensor(arg166_1, (160, 160), (1, 160), 0), out=buf185)
            del arg166_1
            del buf181
            assert_size_stride(arg167_1, (160, ), (1, ), 'input')
            buf186 = reinterpret_tensor(buf170, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf170  # reuse
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_100, x_101, x_102], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34.run(buf186, buf160, arg160_1, arg167_1, buf185, 196, 160, stream=raw_stream0)
            del arg160_1
            del arg167_1
            del buf160
            assert_size_stride(arg168_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, reshape_16, x_88, x_93, x_95, input_43, x_100, x_101, x_102, x_103, input_44], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf187 = extern_kernels.convolution(reinterpret_tensor(buf186, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg168_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf187, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg168_1
            assert_size_stride_grouped((arg169_1, arg170_1, arg171_1, arg172_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf188 = buf187; del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_45], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf188, arg169_1, arg170_1, arg171_1, arg172_1, 31360, stream=raw_stream0)
            del arg169_1
            del arg170_1
            del arg171_1
            del arg172_1
            buf189 = reinterpret_tensor(buf173, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf173  # reuse
            buf190 = reinterpret_tensor(buf172, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf172  # reuse
            buf191 = reinterpret_tensor(buf171, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf188, buf189, buf190, buf191, 392, 80, stream=raw_stream0)
            buf192 = buf175; del buf175  # reuse
            buf193 = buf174; del buf174  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf189, buf190, buf191, buf192, buf193, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg173_1, arg174_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf195 = reinterpret_tensor(buf186, (1, 196, 160), (31360, 160, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf188, buf192, buf193, arg173_1, arg174_1, buf195, 196, 160, stream=raw_stream0)
            del arg173_1
            del arg174_1
            assert_size_stride(arg175_1, (640, 160), (160, 1), 'input')
            buf196 = reinterpret_tensor(buf169, (196, 640), (640, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_105, x_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf195, (196, 160), (160, 1), 0), reinterpret_tensor(arg175_1, (160, 640), (1, 160), 0), out=buf196)
            del arg175_1
            assert_size_stride(arg176_1, (640, ), (1, ), 'input')
            buf197 = reinterpret_tensor(buf196, (1, 196, 640), (125440, 640, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [x_106, x_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf197, arg176_1, 125440, stream=raw_stream0)
            del arg176_1
            assert_size_stride(arg177_1, (160, 640), (640, 1), 'input')
            buf198 = reinterpret_tensor(buf195, (196, 160), (160, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [x_106, x_107, x_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf197, (196, 640), (640, 1), 0), reinterpret_tensor(arg177_1, (640, 160), (1, 640), 0), out=buf198)
            del arg177_1
            assert_size_stride(arg178_1, (160, ), (1, ), 'input')
            buf199 = reinterpret_tensor(buf191, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf191  # reuse
            buf200 = reinterpret_tensor(buf190, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf190  # reuse
            buf201 = reinterpret_tensor(buf189, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_112, x_113], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32.run(buf188, arg178_1, buf198, buf199, buf200, buf201, 196, 2, 80, stream=raw_stream0)
            buf202 = buf193; del buf193  # reuse
            buf203 = buf192; del buf192  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_112, x_113], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf199, buf200, buf201, buf202, buf203, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg180_1, arg181_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf205 = reinterpret_tensor(buf185, (1, 196, 160), (31360, 160, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_112, x_113], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33.run(buf188, arg178_1, buf198, buf202, buf203, arg180_1, arg181_1, buf205, 196, 160, stream=raw_stream0)
            del arg180_1
            del arg181_1
            assert_size_stride_grouped((arg183_1, arg182_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf206 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_112, x_113, qkv_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg183_1, reinterpret_tensor(buf205, (196, 160), (160, 1), 0), reinterpret_tensor(arg182_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf206)
            del arg182_1
            del arg183_1
            assert_size_stride(arg179_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf207 = buf179; del buf179  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, view_20, split_6, q_13, k_13, v_13, x_114], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg179_1, buf207, 192080, stream=raw_stream0)
            del arg179_1
            # Topologically Sorted Source Nodes: [qkv_6, view_20, split_6, q_13, k_13, v_13, x_114], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf208 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf206, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf206, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf206, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf207, False)
            buf209 = buf208[0]
            assert_tensor_metadata(buf209, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf209, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf208
            assert_size_stride(arg184_1, (160, 160), (160, 1), 'input')
            buf213 = reinterpret_tensor(buf205, (196, 160), (160, 1), 0); del buf205  # reuse
            # Topologically Sorted Source Nodes: [transpose_16, x_115, x_116], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf209, (196, 160), (160, 1), 0), reinterpret_tensor(arg184_1, (160, 160), (1, 160), 0), out=buf213)
            del arg184_1
            del buf209
            assert_size_stride(arg185_1, (160, ), (1, ), 'input')
            buf214 = reinterpret_tensor(buf198, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_116, x_117, x_118], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34.run(buf214, buf188, arg178_1, arg185_1, buf213, 196, 160, stream=raw_stream0)
            del arg178_1
            del arg185_1
            del buf188
            assert_size_stride(arg186_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45, reshape_19, x_104, x_109, x_111, input_46, x_116, x_117, x_118, x_119, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf215 = extern_kernels.convolution(reinterpret_tensor(buf214, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg186_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf215, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1, arg190_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf216 = buf215; del buf215  # reuse
            # Topologically Sorted Source Nodes: [input_48], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf216, arg187_1, arg188_1, arg189_1, arg190_1, 31360, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            buf217 = reinterpret_tensor(buf201, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf201  # reuse
            buf218 = reinterpret_tensor(buf200, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf200  # reuse
            buf219 = reinterpret_tensor(buf199, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf216, buf217, buf218, buf219, 392, 80, stream=raw_stream0)
            buf220 = buf203; del buf203  # reuse
            buf221 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf217, buf218, buf219, buf220, buf221, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg191_1, arg192_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf223 = reinterpret_tensor(buf214, (1, 196, 160), (31360, 160, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf216, buf220, buf221, arg191_1, arg192_1, buf223, 196, 160, stream=raw_stream0)
            del arg191_1
            del arg192_1
            assert_size_stride(arg193_1, (640, 160), (160, 1), 'input')
            buf224 = reinterpret_tensor(buf197, (196, 640), (640, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_121, x_122], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf223, (196, 160), (160, 1), 0), reinterpret_tensor(arg193_1, (160, 640), (1, 160), 0), out=buf224)
            del arg193_1
            assert_size_stride(arg194_1, (640, ), (1, ), 'input')
            buf225 = reinterpret_tensor(buf224, (1, 196, 640), (125440, 640, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_123], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf225, arg194_1, 125440, stream=raw_stream0)
            del arg194_1
            assert_size_stride(arg195_1, (160, 640), (640, 1), 'input')
            buf226 = reinterpret_tensor(buf223, (196, 160), (160, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_123, x_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf225, (196, 640), (640, 1), 0), reinterpret_tensor(arg195_1, (640, 160), (1, 640), 0), out=buf226)
            del arg195_1
            assert_size_stride(arg196_1, (160, ), (1, ), 'input')
            buf227 = reinterpret_tensor(buf219, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf219  # reuse
            buf228 = reinterpret_tensor(buf218, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf218  # reuse
            buf229 = reinterpret_tensor(buf217, (1, 196, 1, 2), (392, 2, 392, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_128, x_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_32.run(buf216, arg196_1, buf226, buf227, buf228, buf229, 196, 2, 80, stream=raw_stream0)
            buf230 = buf221; del buf221  # reuse
            buf231 = buf220; del buf220  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_128, x_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_23.run(buf227, buf228, buf229, buf230, buf231, 196, 2, stream=raw_stream0)
            assert_size_stride_grouped((arg198_1, arg199_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf233 = reinterpret_tensor(buf213, (1, 196, 160), (31360, 160, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_128, x_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_33.run(buf216, arg196_1, buf226, buf230, buf231, arg198_1, arg199_1, buf233, 196, 160, stream=raw_stream0)
            del arg198_1
            del arg199_1
            assert_size_stride_grouped((arg201_1, arg200_1), ((480, ), (480, 160)), ((1, ), (160, 1)), 'input')
            buf234 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_128, x_129, qkv_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg201_1, reinterpret_tensor(buf233, (196, 160), (160, 1), 0), reinterpret_tensor(arg200_1, (160, 480), (1, 160), 0), alpha=1, beta=1, out=buf234)
            del arg200_1
            del arg201_1
            assert_size_stride(arg197_1, (5, 196, 196), (38416, 196, 1), 'input')
            buf235 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [qkv_7, view_23, split_7, q_15, k_15, v_15, x_130], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_25.run(arg197_1, buf235, 192080, stream=raw_stream0)
            del arg197_1
            # Topologically Sorted Source Nodes: [qkv_7, view_23, split_7, q_15, k_15, v_15, x_130], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf236 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf234, (1, 5, 196, 32), (94080, 96, 480, 1), 0), reinterpret_tensor(buf234, (1, 5, 196, 32), (94080, 96, 480, 1), 32), reinterpret_tensor(buf234, (1, 5, 196, 32), (94080, 96, 480, 1), 64), buf235, False)
            del buf234
            del buf235
            buf237 = buf236[0]
            assert_tensor_metadata(buf237, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf237, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf236
            assert_size_stride(arg202_1, (160, 160), (160, 1), 'input')
            buf241 = reinterpret_tensor(buf233, (196, 160), (160, 1), 0); del buf233  # reuse
            # Topologically Sorted Source Nodes: [transpose_18, x_131, x_132], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf237, (196, 160), (160, 1), 0), reinterpret_tensor(arg202_1, (160, 160), (1, 160), 0), out=buf241)
            del arg202_1
            del buf237
            assert_size_stride(arg203_1, (160, ), (1, ), 'input')
            buf242 = reinterpret_tensor(buf226, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf226  # reuse
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_132, x_133, x_134], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_34.run(buf242, buf216, arg196_1, arg203_1, buf241, 196, 160, stream=raw_stream0)
            del arg196_1
            del arg203_1
            del buf216
            del buf241
            assert_size_stride(arg204_1, (160, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, reshape_22, x_120, x_125, x_127, input_49, x_132, x_133, x_134, x_135, input_50], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf243 = extern_kernels.convolution(reinterpret_tensor(buf242, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg204_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=160, bias=None)
            assert_tensor_metadata(buf243, (1, 160, 14, 14), (31360, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg204_1
            assert_size_stride_grouped((arg205_1, arg206_1, arg207_1, arg208_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf244 = buf243; del buf243  # reuse
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf244, arg205_1, arg206_1, arg207_1, arg208_1, 31360, stream=raw_stream0)
            del arg205_1
            del arg206_1
            del arg207_1
            del arg208_1
            buf245 = reinterpret_tensor(buf229, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf229  # reuse
            buf246 = reinterpret_tensor(buf228, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf228  # reuse
            buf247 = reinterpret_tensor(buf227, (1, 196, 1, 2), (392, 1, 392, 196), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_137], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_28.run(buf244, buf245, buf246, buf247, 392, 80, stream=raw_stream0)
            buf248 = buf231; del buf231  # reuse
            buf249 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_137], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_29.run(buf245, buf246, buf247, buf248, buf249, 196, 2, stream=raw_stream0)
            del buf245
            del buf246
            del buf247
            assert_size_stride_grouped((arg209_1, arg210_1), ((160, ), (160, )), ((1, ), (1, )), 'input')
            buf251 = reinterpret_tensor(buf242, (1, 196, 160), (31360, 160, 1), 0); del buf242  # reuse
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_137], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_30.run(buf244, buf248, buf249, arg209_1, arg210_1, buf251, 196, 160, stream=raw_stream0)
            del arg209_1
            del arg210_1
            del buf248
            del buf249
            assert_size_stride(arg211_1, (640, 160), (160, 1), 'input')
            buf252 = reinterpret_tensor(buf225, (196, 640), (640, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_137, x_138], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf251, (196, 160), (160, 1), 0), reinterpret_tensor(arg211_1, (160, 640), (1, 160), 0), out=buf252)
            del arg211_1
            assert_size_stride(arg212_1, (640, ), (1, ), 'input')
            buf253 = reinterpret_tensor(buf252, (1, 196, 640), (125440, 640, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_31.run(buf253, arg212_1, 125440, stream=raw_stream0)
            del arg212_1
            assert_size_stride(arg213_1, (160, 640), (640, 1), 'input')
            buf254 = reinterpret_tensor(buf251, (196, 160), (160, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139, x_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf253, (196, 640), (640, 1), 0), reinterpret_tensor(arg213_1, (640, 160), (1, 640), 0), out=buf254)
            del arg213_1
            del buf253
            assert_size_stride(arg214_1, (160, ), (1, ), 'input')
            buf255 = reinterpret_tensor(buf254, (1, 196, 160), (31360, 160, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_141, x_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_35.run(buf255, buf244, arg214_1, 196, 160, stream=raw_stream0)
            del arg214_1
            del buf244
            assert_size_stride(arg215_1, (320, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_51, reshape_25, x_136, x_141, x_143, input_52, x_144, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf256 = extern_kernels.convolution(reinterpret_tensor(buf255, (1, 160, 14, 14), (0, 1, 2240, 160), 0), arg215_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf256, (1, 320, 14, 14), (62720, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg215_1
            del buf255
            assert_size_stride_grouped((arg216_1, arg217_1, arg218_1, arg219_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf257 = empty_strided_cuda((1, 320, 14, 14), (62720, 1, 4480, 320), torch.float32)
            buf258 = buf257; del buf257  # reuse
            # Topologically Sorted Source Nodes: [input_54, x_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_36.run(buf258, buf256, arg216_1, arg217_1, arg218_1, arg219_1, 196, 320, stream=raw_stream0)
            del arg216_1
            del arg217_1
            del arg218_1
            del arg219_1
            del buf256
            assert_size_stride(arg220_1, (320, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_145, input_55], Original ATen: [aten.gelu, aten.convolution]
            buf259 = extern_kernels.convolution(buf258, arg220_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=320, bias=None)
            assert_tensor_metadata(buf259, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg220_1
            assert_size_stride_grouped((arg221_1, arg222_1, arg223_1, arg224_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf260 = buf259; del buf259  # reuse
            buf261 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [input_56, x_146], Original ATen: [aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_gelu_37.run(buf261, arg221_1, arg222_1, arg223_1, arg224_1, 15680, stream=raw_stream0)
            del arg221_1
            del arg222_1
            del arg223_1
            del arg224_1
            assert_size_stride(arg225_1, (320, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_146, input_57], Original ATen: [aten.gelu, aten.convolution]
            buf262 = extern_kernels.convolution(buf261, arg225_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf262, (1, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg225_1
            assert_size_stride_grouped((arg226_1, arg227_1, arg228_1, arg229_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf263 = reinterpret_tensor(buf261, (1, 7, 7, 320), (15680, 1, 2240, 7), 0); del buf261  # reuse
            # Topologically Sorted Source Nodes: [input_58, x_147], Original ATen: [aten._native_batch_norm_legit_no_training, aten.permute]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_permute_38.run(buf262, arg226_1, arg227_1, arg228_1, arg229_1, buf263, 7, 2240, stream=raw_stream0)
            del arg226_1
            del arg227_1
            del arg228_1
            del arg229_1
            buf264 = empty_strided_cuda((1, 49, 1, 3), (147, 3, 147, 1), torch.float32)
            buf265 = empty_strided_cuda((1, 49, 1, 3), (147, 3, 147, 1), torch.float32)
            buf266 = empty_strided_cuda((1, 49, 1, 3), (147, 3, 147, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_native_layer_norm_view_39.run(buf263, buf264, buf265, buf266, 147, 107, stream=raw_stream0)
            buf267 = empty_strided_cuda((1, 49, 1), (49, 1, 49), torch.float32)
            buf268 = empty_strided_cuda((1, 49, 1), (49, 1, 49), torch.float32)
            # Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_40.run(buf264, buf265, buf266, buf267, buf268, 49, 3, stream=raw_stream0)
            assert_size_stride_grouped((arg231_1, arg232_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf270 = reinterpret_tensor(buf262, (1, 49, 320), (15680, 320, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [x_148, x_149], Original ATen: [aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_native_layer_norm_view_41.run(buf263, buf267, buf268, arg231_1, arg232_1, buf270, 15680, stream=raw_stream0)
            del arg231_1
            del arg232_1
            assert_size_stride_grouped((arg234_1, arg233_1), ((960, ), (960, 320)), ((1, ), (320, 1)), 'input')
            buf271 = empty_strided_cuda((49, 960), (960, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_148, x_149, qkv_8], Original ATen: [aten.view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg234_1, reinterpret_tensor(buf270, (49, 320), (320, 1), 0), reinterpret_tensor(arg233_1, (320, 960), (1, 320), 0), alpha=1, beta=1, out=buf271)
            del arg233_1
            del arg234_1
            assert_size_stride(arg230_1, (10, 49, 49), (2401, 49, 1), 'input')
            buf272 = empty_strided_cuda((1, 10, 49, 49), (27440, 2744, 56, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_8, view_26, split_8, q_17, k_17, v_17, x_150], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42.run(arg230_1, buf272, 24010, stream=raw_stream0)
            del arg230_1
            # Topologically Sorted Source Nodes: [qkv_8, view_26, split_8, q_17, k_17, v_17, x_150], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf273 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf271, (1, 10, 49, 32), (47040, 96, 960, 1), 0), reinterpret_tensor(buf271, (1, 10, 49, 32), (47040, 96, 960, 1), 32), reinterpret_tensor(buf271, (1, 10, 49, 32), (47040, 96, 960, 1), 64), buf272, False)
            buf274 = buf273[0]
            assert_tensor_metadata(buf274, (1, 10, 49, 32), (15680, 32, 320, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf274, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf273
            assert_size_stride(arg235_1, (320, 320), (320, 1), 'input')
            buf278 = reinterpret_tensor(buf270, (49, 320), (320, 1), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [transpose_20, x_151, x_152], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf274, (49, 320), (320, 1), 0), reinterpret_tensor(arg235_1, (320, 320), (1, 320), 0), out=buf278)
            del arg235_1
            del buf274
            assert_size_stride(arg236_1, (320, ), (1, ), 'input')
            buf279 = reinterpret_tensor(buf278, (1, 7, 7, 320), (15680, 2240, 320, 1), 0); del buf278  # reuse
            # Topologically Sorted Source Nodes: [x_152, x_153, x_154], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_view_43.run(buf279, buf263, arg236_1, 7, 2240, stream=raw_stream0)
            del arg236_1
            assert_size_stride(arg237_1, (320, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_152, x_153, x_154, x_155, input_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.add, aten.permute, aten.convolution]
            buf280 = extern_kernels.convolution(reinterpret_tensor(buf279, (1, 320, 7, 7), (0, 1, 2240, 320), 0), arg237_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=320, bias=None)
            assert_tensor_metadata(buf280, (1, 320, 7, 7), (15680, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg237_1
            assert_size_stride_grouped((arg238_1, arg239_1, arg240_1, arg241_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf281 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [input_60], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_44.run(buf281, arg238_1, arg239_1, arg240_1, arg241_1, 15680, stream=raw_stream0)
            del arg238_1
            del arg239_1
            del arg240_1
            del arg241_1
            buf282 = reinterpret_tensor(buf266, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf266  # reuse
            buf283 = reinterpret_tensor(buf265, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf265  # reuse
            buf284 = reinterpret_tensor(buf264, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf264  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45.run(buf281, buf282, buf283, buf284, 147, 107, stream=raw_stream0)
            buf285 = buf268; del buf268  # reuse
            buf286 = buf267; del buf267  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46.run(buf282, buf283, buf284, buf285, buf286, 49, 3, stream=raw_stream0)
            assert_size_stride_grouped((arg242_1, arg243_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf288 = reinterpret_tensor(buf279, (1, 49, 320), (15680, 320, 1), 0); del buf279  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47.run(buf281, buf285, buf286, arg242_1, arg243_1, buf288, 49, 320, stream=raw_stream0)
            del arg242_1
            del arg243_1
            assert_size_stride(arg244_1, (1280, 320), (320, 1), 'input')
            buf289 = reinterpret_tensor(buf258, (49, 1280), (1280, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_157, x_158], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf288, (49, 320), (320, 1), 0), reinterpret_tensor(arg244_1, (320, 1280), (1, 320), 0), out=buf289)
            del arg244_1
            assert_size_stride(arg245_1, (1280, ), (1, ), 'input')
            buf290 = reinterpret_tensor(buf289, (1, 49, 1280), (62720, 1280, 1), 0); del buf289  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_48.run(buf290, arg245_1, 62720, stream=raw_stream0)
            del arg245_1
            assert_size_stride(arg246_1, (320, 1280), (1280, 1), 'input')
            buf291 = reinterpret_tensor(buf288, (49, 320), (320, 1), 0); del buf288  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_159, x_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf290, (49, 1280), (1280, 1), 0), reinterpret_tensor(arg246_1, (1280, 320), (1, 1280), 0), out=buf291)
            del arg246_1
            assert_size_stride(arg247_1, (320, ), (1, ), 'input')
            buf292 = reinterpret_tensor(buf284, (1, 49, 1, 3), (147, 3, 147, 1), 0); del buf284  # reuse
            buf293 = reinterpret_tensor(buf283, (1, 49, 1, 3), (147, 3, 147, 1), 0); del buf283  # reuse
            buf294 = reinterpret_tensor(buf282, (1, 49, 1, 3), (147, 3, 147, 1), 0); del buf282  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_49.run(buf281, arg247_1, buf291, buf292, buf293, buf294, 49, 3, 107, stream=raw_stream0)
            buf295 = buf286; del buf286  # reuse
            buf296 = buf285; del buf285  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_view_40.run(buf292, buf293, buf294, buf295, buf296, 49, 3, stream=raw_stream0)
            assert_size_stride_grouped((arg249_1, arg250_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf298 = reinterpret_tensor(buf263, (1, 49, 320), (15680, 320, 1), 0); del buf263  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_native_layer_norm_transpose_view_50.run(buf281, arg247_1, buf291, buf295, buf296, arg249_1, arg250_1, buf298, 49, 320, stream=raw_stream0)
            del arg249_1
            del arg250_1
            assert_size_stride_grouped((arg252_1, arg251_1), ((960, ), (960, 320)), ((1, ), (320, 1)), 'input')
            buf299 = buf271; del buf271  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_164, x_165, qkv_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg252_1, reinterpret_tensor(buf298, (49, 320), (320, 1), 0), reinterpret_tensor(arg251_1, (320, 960), (1, 320), 0), alpha=1, beta=1, out=buf299)
            del arg251_1
            del arg252_1
            assert_size_stride(arg248_1, (10, 49, 49), (2401, 49, 1), 'input')
            buf300 = buf272; del buf272  # reuse
            # Topologically Sorted Source Nodes: [qkv_9, view_29, split_9, q_19, k_19, v_19, x_166], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_constant_pad_nd_expand_permute_slice_split_with_sizes_view_42.run(arg248_1, buf300, 24010, stream=raw_stream0)
            del arg248_1
            # Topologically Sorted Source Nodes: [qkv_9, view_29, split_9, q_19, k_19, v_19, x_166], Original ATen: [aten._unsafe_view, aten.view, aten.split_with_sizes, aten.permute, aten.constant_pad_nd, aten.slice, aten.expand, aten._scaled_dot_product_efficient_attention]
            buf301 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf299, (1, 10, 49, 32), (47040, 96, 960, 1), 0), reinterpret_tensor(buf299, (1, 10, 49, 32), (47040, 96, 960, 1), 32), reinterpret_tensor(buf299, (1, 10, 49, 32), (47040, 96, 960, 1), 64), buf300, False)
            del buf299
            del buf300
            buf302 = buf301[0]
            assert_tensor_metadata(buf302, (1, 10, 49, 32), (15680, 32, 320, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf302, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf301
            assert_size_stride(arg253_1, (320, 320), (320, 1), 'input')
            buf306 = reinterpret_tensor(buf298, (49, 320), (320, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [transpose_22, x_167, x_168], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf302, (49, 320), (320, 1), 0), reinterpret_tensor(arg253_1, (320, 320), (1, 320), 0), out=buf306)
            del arg253_1
            del buf302
            assert_size_stride(arg254_1, (320, ), (1, ), 'input')
            buf307 = reinterpret_tensor(buf291, (1, 7, 7, 320), (15680, 2240, 320, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_168, x_169, x_170], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_transpose_view_51.run(buf307, buf281, arg247_1, arg254_1, buf306, 49, 320, stream=raw_stream0)
            del arg247_1
            del arg254_1
            del buf281
            del buf306
            assert_size_stride(arg255_1, (320, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60, reshape_28, x_156, x_161, x_163, input_61, x_168, x_169, x_170, x_171, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.convolution]
            buf308 = extern_kernels.convolution(reinterpret_tensor(buf307, (1, 320, 7, 7), (0, 1, 2240, 320), 0), arg255_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=320, bias=None)
            assert_tensor_metadata(buf308, (1, 320, 7, 7), (15680, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg255_1
            assert_size_stride_grouped((arg256_1, arg257_1, arg258_1, arg259_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf309 = buf308; del buf308  # reuse
            # Topologically Sorted Source Nodes: [input_63], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_44.run(buf309, arg256_1, arg257_1, arg258_1, arg259_1, 15680, stream=raw_stream0)
            del arg256_1
            del arg257_1
            del arg258_1
            del arg259_1
            buf310 = reinterpret_tensor(buf294, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf294  # reuse
            buf311 = reinterpret_tensor(buf293, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf293  # reuse
            buf312 = reinterpret_tensor(buf292, (1, 49, 1, 3), (147, 1, 147, 49), 0); del buf292  # reuse
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_173], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_45.run(buf309, buf310, buf311, buf312, 147, 107, stream=raw_stream0)
            buf313 = buf296; del buf296  # reuse
            buf314 = buf295; del buf295  # reuse
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_173], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_46.run(buf310, buf311, buf312, buf313, buf314, 49, 3, stream=raw_stream0)
            del buf310
            del buf311
            del buf312
            assert_size_stride_grouped((arg260_1, arg261_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf316 = reinterpret_tensor(buf307, (1, 49, 320), (15680, 320, 1), 0); del buf307  # reuse
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_173], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_native_layer_norm_transpose_view_47.run(buf309, buf313, buf314, arg260_1, arg261_1, buf316, 49, 320, stream=raw_stream0)
            del arg260_1
            del arg261_1
            del buf313
            del buf314
            assert_size_stride(arg262_1, (1280, 320), (320, 1), 'input')
            buf317 = reinterpret_tensor(buf290, (49, 1280), (1280, 1), 0); del buf290  # reuse
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_173, x_174], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf316, (49, 320), (320, 1), 0), reinterpret_tensor(arg262_1, (320, 1280), (1, 320), 0), out=buf317)
            del arg262_1
            assert_size_stride(arg263_1, (1280, ), (1, ), 'input')
            buf318 = reinterpret_tensor(buf317, (1, 49, 1280), (62720, 1280, 1), 0); del buf317  # reuse
            # Topologically Sorted Source Nodes: [x_174, x_175], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_48.run(buf318, arg263_1, 62720, stream=raw_stream0)
            del arg263_1
            assert_size_stride(arg264_1, (320, 1280), (1280, 1), 'input')
            buf319 = reinterpret_tensor(buf316, (49, 320), (320, 1), 0); del buf316  # reuse
            # Topologically Sorted Source Nodes: [x_174, x_175, x_177], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf318, (49, 1280), (1280, 1), 0), reinterpret_tensor(arg264_1, (1280, 320), (1, 1280), 0), out=buf319)
            del arg264_1
            del buf318
            assert_size_stride(arg265_1, (320, ), (1, ), 'input')
            buf320 = empty_strided_cuda((1, 320, 1, 1), (320, 1, 320, 320), torch.float32)
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_177, x_179, input_64, x_180, x_181], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_permute_transpose_view_52.run(buf309, arg265_1, buf319, buf320, 320, 49, stream=raw_stream0)
            del arg265_1
            del buf309
            del buf319
            assert_size_stride_grouped((arg266_1, arg267_1), ((320, ), (320, )), ((1, ), (1, )), 'input')
            buf324 = reinterpret_tensor(buf320, (1, 1, 1, 320), (320, 1, 320, 1), 0); del buf320  # reuse
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_177, x_179, input_64, x_180, x_181, x_182, x_183], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.mean, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training__unsafe_view_add_addmm_mean_native_layer_norm_permute_transpose_view_53.run(buf324, arg266_1, arg267_1, 1, 320, stream=raw_stream0)
            del arg266_1
            del arg267_1
            assert_size_stride_grouped((arg269_1, arg268_1), ((1000, ), (1000, 320)), ((1, ), (320, 1)), 'input')
            buf325 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_63, reshape_31, x_172, x_177, x_179, input_64, x_180, x_181, x_182, x_183, x_184, x_185, x_187], Original ATen: [aten._native_batch_norm_legit_no_training, aten.view, aten.transpose, aten.addmm, aten._unsafe_view, aten.add, aten.permute, aten.mean, aten.native_layer_norm, aten.t]
            extern_kernels.addmm(arg269_1, reinterpret_tensor(buf324, (1, 320), (0, 1), 0), reinterpret_tensor(arg268_1, (320, 1000), (1, 320), 0), alpha=1, beta=1, out=buf325)
            del arg268_1
            del arg269_1
            del buf324
        return (buf325, )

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
    arg6_1 = rand_strided((64, 32, 3, 3), (288, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((64, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((256, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((64, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((128, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((4, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((4, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((160, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((5, 196, 196), (38416, 196, 1), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((480, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((160, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((320, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((320, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((320, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((10, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((960, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((320, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((320, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((1280, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((320, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((10, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((960, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((960, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((320, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((320, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((1280, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((320, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((1000, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

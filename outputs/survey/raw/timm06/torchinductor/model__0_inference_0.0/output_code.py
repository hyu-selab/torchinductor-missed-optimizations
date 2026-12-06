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
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg2_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %convolution : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/42/c42rcdpi6vb6iwaqtnxjda6ickh23j5gswykpnsoejmxtcsb63gp.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[16, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 3456, 'x': 1728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/wg/cwg5dm6v6oa2ahphog2dnf274av4m56pkmoy55dbmzkvin6pgi6i.py
# Topologically Sorted Source Nodes: [x, x_1, x_2], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x => convolution
#   x_1 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   x_2 => add_2, erf, mul_2, mul_3, mul_4
# Graph fragment:
#   %buf2 : Tensor "f32[1, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %add_1 : Tensor "f32[1, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=add_1]
#   %convolution : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg3_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg4_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg6_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %mul_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %mul_3 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_3,), kwargs = {})
#   %add_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %add_2), kwargs = {})
#   return %add_1,%mul_4
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2408768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 200704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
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


# kernel path: /workspace/work/survey/cache/yo/cyouvwthelh32ppscixdzzenj3s2h4ublu5kavidsga6if5ngw56.py
# Topologically Sorted Source Nodes: [x_2, x_3], Original ATen: [aten.gelu, aten.convolution]
# Source node to ATen node mapping:
#   x_2 => add_2, erf, mul_2, mul_3, mul_4
#   x_3 => convolution_1
# Graph fragment:
#   %arg7_1 : Tensor "f32[32, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %mul_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %mul_3 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_3,), kwargs = {})
#   %add_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %add_2), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_4, %arg7_1, %arg8_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf5
triton_poi_fused_convolution_gelu_3 = async_compile.triton('triton_poi_fused_convolution_gelu_3', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_gelu_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 36864, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_gelu_3(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 16)
    y1 = yindex // 16
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 16*x2 + 144*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tb/ctbhmfyljcooina6ojyjigo4lwsur735jbxrltmtq3qo3b4dobv7.py
# Topologically Sorted Source Nodes: [x_2, x_3, x_4, x_5], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_2 => add_2, erf, mul_2, mul_3, mul_4
#   x_3 => convolution_1
#   x_4 => add_3, add_4, mul_5, mul_6, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   x_5 => add_5, erf_1, mul_7, mul_8, mul_9
# Graph fragment:
#   %buf6 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=buf6]
#   %arg8_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %arg11_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg12_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %add_4 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=add_4]
#   %mul_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.5), kwargs = {})
#   %mul_3 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_3,), kwargs = {})
#   %add_2 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %add_2), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_4, %arg7_1, %arg8_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg11_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_4 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %unsqueeze_15), kwargs = {})
#   %mul_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, 0.5), kwargs = {})
#   %mul_8 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_8,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %add_5), kwargs = {})
#   return %add_4,%mul_9
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1204864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yx/cyxpj2tkcxttz5wbebjdfxgqvn6gaqpsw4su4qys52dus2gazw6k.py
# Topologically Sorted Source Nodes: [x_5, x_6, x_7, x_8], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_5 => add_5, erf_1, mul_7, mul_8, mul_9
#   x_6 => convolution_2
#   x_7 => add_6, add_7, mul_10, mul_11, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   x_8 => add_8, erf_2, mul_12, mul_13, mul_14
# Graph fragment:
#   %buf9 : Tensor "f32[1, 128, 56, 56][401408, 1, 7168, 128]cuda:0" = PlaceHolder[target=buf9]
#   %arg14_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %arg16_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %add_7 : Tensor "f32[1, 128, 56, 56][401408, 1, 7168, 128]cuda:0" = PlaceHolder[target=add_7]
#   %mul_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, 0.5), kwargs = {})
#   %mul_8 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_4, 0.7071067811865476), kwargs = {})
#   %erf_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_8,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_1, 1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %add_5), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_9, %arg13_1, %arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_16 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_6 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_7 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_23), kwargs = {})
#   %mul_12 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_7, 0.5), kwargs = {})
#   %mul_13 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_7, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_13,), kwargs = {})
#   %add_8 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %add_8), kwargs = {})
#   return %add_7,%mul_14
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4819456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 401408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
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


# kernel path: /workspace/work/survey/cache/cs/ccsxbp2pecpubkb66sn4pn6puw5tey6tzkzow65k2nqx6yzxf4qb.py
# Topologically Sorted Source Nodes: [x_11, x_13, x_14, gamma, mul, x_16], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma => view
#   mul => mul_22
#   x_11 => add_11, erf_3, mul_17, mul_18, mul_19
#   x_13 => convolution_4
#   x_14 => add_12, add_13, mul_20, mul_21, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   x_16 => add_14
# Graph fragment:
#   %mul_9 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=mul_9]
#   %buf15 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=buf15]
#   %arg26_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %arg31_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %mul_17 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_10, 0.5), kwargs = {})
#   %mul_18 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_10, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_18,), kwargs = {})
#   %add_11 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, %add_11), kwargs = {})
#   %convolution_4 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_19, %arg25_1, %arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg27_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %add_12 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_21 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_13 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %unsqueeze_39), kwargs = {})
#   %view : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg31_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_22 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_13, %view), kwargs = {})
#   %add_14 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_22), kwargs = {})
#   return %add_14
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1606400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp0 + tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xl/cxlthbarpxcr2ozgd3otc64jvms6rktxvifvsv7ahas6r52t7gkg.py
# Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27, x_28], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_1 => view_1
#   mul_1 => mul_35
#   x_22 => add_20, erf_5, mul_30, mul_31, mul_32
#   x_24 => convolution_7
#   x_25 => add_21, add_22, mul_33, mul_34, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   x_27 => add_23
#   x_28 => convolution_8
# Graph fragment:
#   %arg51_1 : Tensor "f32[48, 32, 3, 3][288, 9, 3, 1]cuda:0" = PlaceHolder[target=arg51_1]
#   %mul_30 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_19, 0.5), kwargs = {})
#   %mul_31 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_19, 0.7071067811865476), kwargs = {})
#   %erf_5 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_31,), kwargs = {})
#   %add_20 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_5, 1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %add_20), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_32, %arg44_1, %arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg46_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %add_21 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg47_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_33 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg48_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_33, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_22 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_34, %unsqueeze_63), kwargs = {})
#   %view_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg50_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_35 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_22, %view_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %mul_35), kwargs = {})
#   %convolution_8 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_23, %arg51_1, %arg52_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf25
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_7', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 110592, 'x': 55296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1536
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 32)
    y1 = yindex // 32
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 32*x2 + 288*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/go/cgogqlpaf2qic34kg2a2hquztkiwdgbqvk3nqsm3irfezfrg3hbu.py
# Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27, x_28, x_29], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_1 => view_1
#   mul_1 => mul_35
#   x_22 => add_20, erf_5, mul_30, mul_31, mul_32
#   x_24 => convolution_7
#   x_25 => add_21, add_22, mul_33, mul_34, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   x_27 => add_23
#   x_28 => convolution_8
#   x_29 => add_24, add_25, mul_36, mul_37, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
# Graph fragment:
#   %buf26 : Tensor "f32[1, 48, 28, 28][37632, 1, 1344, 48]cuda:0" = PlaceHolder[target=buf26]
#   %arg52_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %arg53_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %arg54_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %arg56_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %mul_30 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_19, 0.5), kwargs = {})
#   %mul_31 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_19, 0.7071067811865476), kwargs = {})
#   %erf_5 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_31,), kwargs = {})
#   %add_20 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_5, 1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 128, 56, 56][401408, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %add_20), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_32, %arg44_1, %arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg46_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %add_21 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg47_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_33 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg48_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_33, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_22 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_34, %unsqueeze_63), kwargs = {})
#   %view_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg50_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_35 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_22, %view_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %mul_35), kwargs = {})
#   %convolution_8 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_23, %arg51_1, %arg52_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg53_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_24 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg54_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_24,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg55_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg56_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_25 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %unsqueeze_71), kwargs = {})
#   return %add_25
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 452544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ig/cig2ozby55stxnhk2gd7gurgr3i3prdef755ibbcco5iy2jpnzsn.py
# Topologically Sorted Source Nodes: [x_30, x_31, x_32], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x_30 => convolution_9
#   x_31 => add_26, add_27, mul_38, mul_39, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   x_32 => add_28, erf_6, mul_40, mul_41, mul_42
# Graph fragment:
#   %buf28 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=buf28]
#   %arg58_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %arg59_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %arg61_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg61_1]
#   %arg62_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %add_27 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=add_27]
#   %convolution_9 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_25, %arg57_1, %arg58_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_72 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_73), kwargs = {})
#   %add_26 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg60_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_26,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_38 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg61_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_39 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_27 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_79), kwargs = {})
#   %mul_40 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 0.5), kwargs = {})
#   %mul_41 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_27, 0.7071067811865476), kwargs = {})
#   %erf_6 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_41,), kwargs = {})
#   %add_28 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_6, 1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %add_28), kwargs = {})
#   return %add_27,%mul_42
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1810176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 192)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ii/cii3o4xft3afp77hm6nysozhdcgtzzvyawwihycey2vkwpsjgqlj.py
# Topologically Sorted Source Nodes: [x_35, x_37, x_38, gamma_2, mul_2, x_40], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_2 => view_2
#   mul_2 => mul_50
#   x_35 => add_31, erf_7, mul_45, mul_46, mul_47
#   x_37 => convolution_11
#   x_38 => add_32, add_33, mul_48, mul_49, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   x_40 => add_34
# Graph fragment:
#   %add_25 : Tensor "f32[1, 48, 28, 28][37632, 1, 1344, 48]cuda:0" = PlaceHolder[target=add_25]
#   %buf34 : Tensor "f32[1, 48, 28, 28][37632, 1, 1344, 48]cuda:0" = PlaceHolder[target=buf34]
#   %arg70_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %arg72_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %arg73_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %arg74_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %arg75_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %mul_45 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_30, 0.5), kwargs = {})
#   %mul_46 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_30, 0.7071067811865476), kwargs = {})
#   %erf_7 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_46,), kwargs = {})
#   %add_31 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_7, 1), kwargs = {})
#   %mul_47 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_45, %add_31), kwargs = {})
#   %convolution_11 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_47, %arg69_1, %arg70_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_88 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_32 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg72_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_32,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_48 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_49 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg74_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_33 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %unsqueeze_95), kwargs = {})
#   %view_2 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg75_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_50 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_33, %view_2), kwargs = {})
#   %add_34 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_25, %mul_50), kwargs = {})
#   return %add_34
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 603264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp0 + tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2q/c2qfdj6aulcr4xm7jwmwvsqarmco6mjaqpvrjn4cu5hcph2pk2zr.py
# Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51, x_52], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_3 => view_3
#   mul_3 => mul_63
#   x_46 => add_40, erf_9, mul_58, mul_59, mul_60
#   x_48 => convolution_14
#   x_49 => add_41, add_42, mul_61, mul_62, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   x_51 => add_43
#   x_52 => convolution_15
# Graph fragment:
#   %arg95_1 : Tensor "f32[96, 48, 3, 3][432, 9, 3, 1]cuda:0" = PlaceHolder[target=arg95_1]
#   %mul_58 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_39, 0.5), kwargs = {})
#   %mul_59 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_39, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_59,), kwargs = {})
#   %add_40 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %add_40), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_60, %arg88_1, %arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_41 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg91_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_41,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg92_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg93_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_42 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %unsqueeze_119), kwargs = {})
#   %view_3 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg94_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_63 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_42, %view_3), kwargs = {})
#   %add_43 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_34, %mul_63), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_43, %arg95_1, %arg96_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf44
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8192, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 331776, 'x': 165888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4608
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 48)
    y1 = yindex // 48
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 48*x2 + 432*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ta/ctagdixbjuhomhjvzziakbwvpct4guwvgjazbo7sc3k7izxzgpwo.py
# Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51, x_52, x_53], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_3 => view_3
#   mul_3 => mul_63
#   x_46 => add_40, erf_9, mul_58, mul_59, mul_60
#   x_48 => convolution_14
#   x_49 => add_41, add_42, mul_61, mul_62, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   x_51 => add_43
#   x_52 => convolution_15
#   x_53 => add_44, add_45, mul_64, mul_65, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
# Graph fragment:
#   %buf45 : Tensor "f32[1, 96, 14, 14][18816, 1, 1344, 96]cuda:0" = PlaceHolder[target=buf45]
#   %arg96_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %arg97_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %mul_58 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_39, 0.5), kwargs = {})
#   %mul_59 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_39, 0.7071067811865476), kwargs = {})
#   %erf_9 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_59,), kwargs = {})
#   %add_40 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_9, 1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 192, 28, 28][150528, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %add_40), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_60, %arg88_1, %arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_41 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg91_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_41,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg92_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg93_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_42 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %unsqueeze_119), kwargs = {})
#   %view_3 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg94_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_63 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_42, %view_3), kwargs = {})
#   %add_43 : Tensor "f32[1, 48, 28, 28][37632, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_34, %mul_63), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_43, %arg95_1, %arg96_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %add_44 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg99_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_65 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %unsqueeze_127), kwargs = {})
#   return %add_45
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 227712}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6b/c6bsobmb3qsewbiiwt4f7gomtg6tqlyfhehwdmdypmpifoz2ceqz.py
# Topologically Sorted Source Nodes: [x_54, x_55, x_56], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x_54 => convolution_16
#   x_55 => add_46, add_47, mul_66, mul_67, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   x_56 => add_48, erf_10, mul_68, mul_69, mul_70
# Graph fragment:
#   %buf47 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=buf47]
#   %arg102_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %arg103_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %add_47 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=add_47]
#   %convolution_16 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_45, %arg101_1, %arg102_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg103_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_129), kwargs = {})
#   %add_46 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_66 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_67 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_47 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %unsqueeze_135), kwargs = {})
#   %mul_68 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_47, 0.5), kwargs = {})
#   %mul_69 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_47, 0.7071067811865476), kwargs = {})
#   %erf_10 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_69,), kwargs = {})
#   %add_48 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_10, 1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %add_48), kwargs = {})
#   return %add_47,%mul_70
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 910848}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 384)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fc/cfccz4k6gxktbkooykd7owchvvvkbdavgfcaoiifhyjon35oborf.py
# Topologically Sorted Source Nodes: [x_59, x_61, x_62, gamma_4, mul_4, x_64], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_4 => view_4
#   mul_4 => mul_78
#   x_59 => add_51, erf_11, mul_73, mul_74, mul_75
#   x_61 => convolution_18
#   x_62 => add_52, add_53, mul_76, mul_77, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   x_64 => add_54
# Graph fragment:
#   %add_45 : Tensor "f32[1, 96, 14, 14][18816, 1, 1344, 96]cuda:0" = PlaceHolder[target=add_45]
#   %buf53 : Tensor "f32[1, 96, 14, 14][18816, 1, 1344, 96]cuda:0" = PlaceHolder[target=buf53]
#   %arg114_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %arg116_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %arg119_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %mul_73 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_50, 0.5), kwargs = {})
#   %mul_74 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_50, 0.7071067811865476), kwargs = {})
#   %erf_11 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_74,), kwargs = {})
#   %add_51 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_11, 1), kwargs = {})
#   %mul_75 : Tensor "f32[1, 384, 14, 14][75264, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_73, %add_51), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_75, %arg113_1, %arg114_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_144 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_145), kwargs = {})
#   %add_52 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_76 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_77 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_76, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_53 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_77, %unsqueeze_151), kwargs = {})
#   %view_4 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg119_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_78 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_53, %view_4), kwargs = {})
#   %add_54 : Tensor "f32[1, 96, 14, 14][18816, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %mul_78), kwargs = {})
#   return %add_54
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 303360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp0 + tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gn/cgnnp6aeusr7crqnq3ugo4ksxrzrnsh52xlxhfkd43qvtsmu5v7v.py
# Topologically Sorted Source Nodes: [x_65, x_66, x_67], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x_65 => convolution_19
#   x_66 => add_55, add_56, mul_79, mul_80, rsqrt_19, sub_19, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   x_67 => add_57, erf_12, mul_81, mul_82, mul_83
# Graph fragment:
#   %buf55 : Tensor "f32[1, 288, 14, 14][56448, 1, 4032, 288]cuda:0" = PlaceHolder[target=buf55]
#   %arg121_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %arg123_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %arg124_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %arg125_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %add_56 : Tensor "f32[1, 288, 14, 14][56448, 1, 4032, 288]cuda:0" = PlaceHolder[target=add_56]
#   %convolution_19 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_54, %arg120_1, %arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_152 : Tensor "f32[288, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg122_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[288, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_19 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_19, %unsqueeze_153), kwargs = {})
#   %add_55 : Tensor "f32[288][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg123_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[288][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_55,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[288, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[288, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_79 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[288, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[288, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[288, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[288, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_56 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_80, %unsqueeze_159), kwargs = {})
#   %mul_81 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_56, 0.5), kwargs = {})
#   %mul_82 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_56, 0.7071067811865476), kwargs = {})
#   %erf_12 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_82,), kwargs = {})
#   %add_57 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_12, 1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 288, 14, 14][56448, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %add_57), kwargs = {})
#   return %add_56,%mul_83
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 683136}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 56448
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 288)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dr/cdrv5iox4fnzchfs5bmav676guupmof7txwx3za4sex33ks26qtn.py
# Topologically Sorted Source Nodes: [x_98, x_99], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_98 => convolution_28
#   x_99 => add_82, add_83, mul_118, mul_119, rsqrt_28, sub_28, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
# Graph fragment:
#   %buf79 : Tensor "f32[1, 96, 7, 7][4704, 1, 672, 96]cuda:0" = PlaceHolder[target=buf79]
#   %arg178_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %arg179_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg179_1]
#   %arg180_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %arg181_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg181_1]
#   %arg182_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %convolution_28 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_81, %arg177_1, %arg178_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96), kwargs = {})
#   %unsqueeze_224 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg179_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %sub_28 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_225), kwargs = {})
#   %add_82 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg180_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %mul_118 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_227), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg181_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_119 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_118, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_83 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_119, %unsqueeze_231), kwargs = {})
#   return %add_83
triton_poi_fused__native_batch_norm_legit_no_training_convolution_16 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 58368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gr/cgr5b2yr42csd3m2xivsh733of3zgruq4jyfzwqjhy2ic7vl7eon.py
# Topologically Sorted Source Nodes: [x_100, x_101], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_100 => convolution_29
#   x_101 => add_84, add_85, mul_120, mul_121, rsqrt_29, sub_29, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, unsqueeze_236, unsqueeze_237, unsqueeze_238, unsqueeze_239
# Graph fragment:
#   %buf81 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0" = PlaceHolder[target=buf81]
#   %arg184_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg184_1]
#   %arg185_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %arg186_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg186_1]
#   %arg187_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg187_1]
#   %arg188_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg188_1]
#   %convolution_29 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_83, %arg183_1, %arg184_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_232 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_232, -1), kwargs = {})
#   %sub_29 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_233), kwargs = {})
#   %add_84 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg186_1, 1e-05), kwargs = {})
#   %rsqrt_29 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_84,), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_29, -1), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, -1), kwargs = {})
#   %mul_120 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %unsqueeze_235), kwargs = {})
#   %unsqueeze_236 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_237 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_236, -1), kwargs = {})
#   %mul_121 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_120, %unsqueeze_237), kwargs = {})
#   %unsqueeze_238 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg188_1, -1), kwargs = {})
#   %unsqueeze_239 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_238, -1), kwargs = {})
#   %add_85 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_121, %unsqueeze_239), kwargs = {})
#   return %add_85
triton_poi_fused__native_batch_norm_legit_no_training_convolution_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 50176, 'x': 105472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_17(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 256*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 49*y0), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wj/cwjyeqe3zm6z3m3i3hkdbvdlsnwuu6wlbttksqbfvgxmfqc2zzlc.py
# Topologically Sorted Source Nodes: [matmul, attn, attn_1], Original ATen: [aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   attn => mul_128
#   attn_1 => add_92
#   matmul => view_13
# Graph fragment:
#   %bmm : Tensor "f32[8, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg207_1 : Tensor "f32[8, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=arg207_1]
#   %view_13 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 8, 49, 49]), kwargs = {})
#   %mul_128 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.1767766952966369), kwargs = {})
#   %add_92 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_128, %arg207_1), kwargs = {})
#   return %add_92
triton_poi_fused_add_mul_view_18 = async_compile.triton('triton_poi_fused_add_mul_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_mul_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 153664, 'x': 153664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_view_18(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 8
    xnumel = 2401
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 2401*y0), xmask & ymask)
    tmp3 = tl.load(in_ptr1 + (x1 + 2401*y0), xmask & ymask)
    tmp1 = tl.full([1, 1], 0.1767766952966369, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp4 = tmp2 + tmp3
    tl.store(out_ptr0 + (y0 + 8*x1), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ag/cagrrjnorwomsukeg77tyfvemrh5wgqauftbnjv73245odycdypv.py
# Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   attn => mul_128
#   attn_1 => add_92
#   attn_2 => convolution_33
#   matmul => view_13
# Graph fragment:
#   %buf87 : Tensor "f32[1, 8, 49, 49][19208, 1, 392, 8]cuda:0" = PlaceHolder[target=buf87]
#   %arg209_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg209_1]
#   %view_13 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 8, 49, 49]), kwargs = {})
#   %mul_128 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.1767766952966369), kwargs = {})
#   %add_92 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_128, %arg207_1), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_92, %arg208_1, %arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %prepare_softmax_online_default_4 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%convolution_33, -1), kwargs = {})
#   return %getitem_8,%getitem_9
triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19 = async_compile.triton('triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 83136, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 392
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
    x0 = (xindex % 8)
    x1 = xindex // 8
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8*r0_2 + 392*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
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
    tl.store(out_ptr0 + (x3), tmp8, xmask)
    tl.store(out_ptr1 + (x3), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w3/cw3eurppniqzgjr43hmocuihtngziaq7d262j5rwh55cjf5ialud.py
# Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
# Source node to ATen node mapping:
#   attn => mul_128
#   attn_1 => add_92
#   attn_2 => convolution_33
#   attn_3 => div, exp_default_4, sub_tensor_4
#   matmul => view_13
# Graph fragment:
#   %buf87 : Tensor "f32[1, 8, 49, 49][19208, 1, 392, 8]cuda:0" = PlaceHolder[target=buf87]
#   %arg209_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg209_1]
#   %getitem_8 : Tensor "f32[1, 8, 49, 1][392, 1, 8, 392]cuda:0" = PlaceHolder[target=getitem_8]
#   %getitem_9 : Tensor "f32[1, 8, 49, 1][392, 1, 8, 392]cuda:0" = PlaceHolder[target=getitem_9]
#   %view_13 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 8, 49, 49]), kwargs = {})
#   %mul_128 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.1767766952966369), kwargs = {})
#   %add_92 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_128, %arg207_1), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_92, %arg208_1, %arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_tensor_4 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %getitem_8), kwargs = {})
#   %exp_default_4 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_4,), kwargs = {})
#   %div : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_4, %getitem_9), kwargs = {})
#   return %div
triton_poi_fused__softmax_add_convolution_mul_view_20 = async_compile.triton('triton_poi_fused__softmax_add_convolution_mul_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__softmax_add_convolution_mul_view_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 233664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__softmax_add_convolution_mul_view_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 19208
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 8)
    x2 = xindex // 392
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0 + 8*x2), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr2 + (x0 + 8*x2), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp5 = libdevice.exp(tmp4)
    tmp7 = (tmp5 / tmp6)
    tl.store(in_out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h5/ch54nvmtkn66mp36jmkhemo3zd7prc366qdvjrtbjvekcpole46k.py
# Topologically Sorted Source Nodes: [x_104, x_105, x_106], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_104 => convolution_31
#   x_105 => add_88, add_89, mul_124, mul_125, rsqrt_31, sub_31, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253, unsqueeze_254, unsqueeze_255
#   x_106 => convolution_32
# Graph fragment:
#   %buf92 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=buf92]
#   %arg196_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg196_1]
#   %arg197_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg197_1]
#   %arg198_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg198_1]
#   %arg199_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg199_1]
#   %arg200_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg200_1]
#   %add_89 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0" = PlaceHolder[target=add_89]
#   %convolution_31 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_83, %arg195_1, %arg196_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_248 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg197_1, -1), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, -1), kwargs = {})
#   %sub_31 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_31, %unsqueeze_249), kwargs = {})
#   %add_88 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg198_1, 1e-05), kwargs = {})
#   %rsqrt_31 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_88,), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_31, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %mul_124 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %unsqueeze_251), kwargs = {})
#   %unsqueeze_252 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg199_1, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %mul_125 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_124, %unsqueeze_253), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %add_89 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_125, %unsqueeze_255), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_89, %arg201_1, %arg202_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024), kwargs = {})
#   return %add_89,%buf96
triton_poi_fused__native_batch_norm_legit_no_training_convolution_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 602112, 'x': 421888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 1024*x1), xmask)
    tmp1 = tl.load(in_ptr1 + (y0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (y0), None, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (y0), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (y0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 49*y0), tmp13, xmask)
    tl.store(out_ptr1 + (y0 + 1024*x1), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yu/cyuewb6bhi7c3bnujnwjde43gag2yblhrjfv5sgq7j5equxeh6ij.py
# Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3, attn_4], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
# Source node to ATen node mapping:
#   attn => mul_128
#   attn_1 => add_92
#   attn_2 => convolution_33
#   attn_3 => div, exp_default_4, sub_tensor_4
#   attn_4 => convolution_34
#   matmul => view_13
# Graph fragment:
#   %buf91 : Tensor "f32[1, 8, 49, 49][19208, 1, 392, 8]cuda:0" = PlaceHolder[target=buf91]
#   %arg211_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg211_1]
#   %view_13 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 8, 49, 49]), kwargs = {})
#   %mul_128 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.1767766952966369), kwargs = {})
#   %add_92 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_128, %arg207_1), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_92, %arg208_1, %arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sub_tensor_4 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %getitem_8), kwargs = {})
#   %exp_default_4 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_4,), kwargs = {})
#   %div : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_4, %getitem_9), kwargs = {})
#   %convolution_34 : Tensor "f32[1, 8, 49, 49][19208, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div, %arg210_1, %arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %expand_2
triton_poi_fused__softmax_add_convolution_mul_view_22 = async_compile.triton('triton_poi_fused__softmax_add_convolution_mul_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__softmax_add_convolution_mul_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 76832, 'x': 153696}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__softmax_add_convolution_mul_view_22(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 8
    xnumel = 2401
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 8*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x1 + 2401*y0), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jw/cjwrosk7egdn45pvcu3ewe7pmlacynuptmcr4goc2i3asehl4e57.py
# Topologically Sorted Source Nodes: [matmul_1, x_108, reshape_3, x_106, x_107, x_109], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   matmul_1 => view_16
#   reshape_3 => clone, view_17
#   x_106 => convolution_32
#   x_107 => add_90, add_91, mul_126, mul_127, rsqrt_32, sub_32, unsqueeze_256, unsqueeze_257, unsqueeze_258, unsqueeze_259, unsqueeze_260, unsqueeze_261, unsqueeze_262, unsqueeze_263
#   x_108 => permute_3
#   x_109 => add_93
# Graph fragment:
#   %bmm_1 : Tensor "f32[8, 49, 128][6272, 128, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %buf97 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=buf97]
#   %arg202_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg202_1]
#   %arg203_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg203_1]
#   %arg204_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg204_1]
#   %arg205_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %arg206_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg206_1]
#   %view_16 : Tensor "f32[1, 8, 49, 128][50176, 6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [1, 8, 49, 128]), kwargs = {})
#   %permute_3 : Tensor "f32[1, 8, 128, 49][50176, 6272, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_16, [0, 1, 3, 2]), kwargs = {})
#   %clone : Tensor "f32[1, 8, 128, 49][50176, 6272, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view_17 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 1024, 7, 7]), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_89, %arg201_1, %arg202_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024), kwargs = {})
#   %unsqueeze_256 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg203_1, -1), kwargs = {})
#   %unsqueeze_257 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_256, -1), kwargs = {})
#   %sub_32 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_32, %unsqueeze_257), kwargs = {})
#   %add_90 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg204_1, 1e-05), kwargs = {})
#   %rsqrt_32 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_90,), kwargs = {})
#   %unsqueeze_258 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_32, -1), kwargs = {})
#   %unsqueeze_259 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_258, -1), kwargs = {})
#   %mul_126 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_32, %unsqueeze_259), kwargs = {})
#   %unsqueeze_260 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg205_1, -1), kwargs = {})
#   %unsqueeze_261 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_260, -1), kwargs = {})
#   %mul_127 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_126, %unsqueeze_261), kwargs = {})
#   %unsqueeze_262 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg206_1, -1), kwargs = {})
#   %unsqueeze_263 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_262, -1), kwargs = {})
#   %add_91 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_127, %unsqueeze_263), kwargs = {})
#   %add_93 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_17, %add_91), kwargs = {})
#   return %add_93
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 823296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1024)
    x1 = xindex // 1024
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (128*x1 + 6272*(x0 // 128) + ((x0 % 128))), xmask)
    tmp1 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp15 = tmp0 + tmp14
    tl.store(in_out_ptr0 + (x2), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wu/cwusyjmz4khugqpxku5fqpledqg4syjwy6dkbb2f7stdbzirldjt.py
# Topologically Sorted Source Nodes: [x_110, x_111], Original ATen: [aten.arange, aten._to_copy, aten.add, aten.mul, aten.sub, aten.clamp, aten.view, aten._unsafe_index, aten.gelu]
# Source node to ATen node mapping:
#   x_110 => _unsafe_index, _unsafe_index_1, _unsafe_index_2, _unsafe_index_3, add_100, add_94, add_95, add_96, add_97, add_98, add_99, clamp_max, clamp_max_1, clamp_max_2, clamp_max_3, clamp_min, clamp_min_1, clamp_min_2, clamp_min_3, convert_element_type_66, convert_element_type_67, convert_element_type_68, convert_element_type_69, iota, iota_1, mul_129, mul_130, mul_131, mul_132, mul_133, sub_34, sub_35, sub_36, sub_37, sub_38, sub_39, sub_40, view_18
#   x_111 => add_101, erf_18, mul_134, mul_135, mul_136
# Graph fragment:
#   %add_93 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=add_93]
#   %mul_132 : Tensor "f32[1, 1024, 14, 14][200704, 1, 14336, 1024]cuda:0" = PlaceHolder[target=mul_132]
#   %sub_40 : Tensor "f32[1, 1024, 14, 14][200704, 1, 14336, 1024]cuda:0" = PlaceHolder[target=sub_40]
#   %add_100 : Tensor "f32[1, 1024, 14, 14][200704, 1, 14336, 1024]cuda:0" = PlaceHolder[target=add_100]
#   %iota : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %convert_element_type_66 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota, torch.float32), kwargs = {})
#   %add_94 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_66, 0.5), kwargs = {})
#   %mul_129 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_94, 0.5), kwargs = {})
#   %sub_34 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_129, 0.5), kwargs = {})
#   %clamp_min : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_34, 0.0), kwargs = {})
#   %view_18 : Tensor "f32[14, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clamp_min, [14, 1]), kwargs = {})
#   %convert_element_type_67 : Tensor "i64[14, 1][1, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%view_18, torch.int64), kwargs = {})
#   %add_95 : Tensor "i64[14, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_67, 1), kwargs = {})
#   %clamp_max : Tensor "i64[14, 1][1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_95, 6), kwargs = {})
#   %iota_1 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %convert_element_type_68 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota_1, torch.float32), kwargs = {})
#   %add_96 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_68, 0.5), kwargs = {})
#   %mul_130 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_96, 0.5), kwargs = {})
#   %sub_35 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_130, 0.5), kwargs = {})
#   %clamp_min_1 : Tensor "f32[14][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_35, 0.0), kwargs = {})
#   %convert_element_type_69 : Tensor "i64[14][1]cuda:0"[num_users=4] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%clamp_min_1, torch.int64), kwargs = {})
#   %add_97 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convert_element_type_69, 1), kwargs = {})
#   %clamp_max_1 : Tensor "i64[14][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%add_97, 6), kwargs = {})
#   %_unsafe_index_3 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%add_93, [None, None, %clamp_max, %clamp_max_1]), kwargs = {})
#   %_unsafe_index_2 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%add_93, [None, None, %clamp_max, %convert_element_type_69]), kwargs = {})
#   %sub_38 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%_unsafe_index_3, %_unsafe_index_2), kwargs = {})
#   %sub_36 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clamp_min_1, %convert_element_type_69), kwargs = {})
#   %clamp_min_2 : Tensor "f32[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_36, 0.0), kwargs = {})
#   %clamp_max_2 : Tensor "f32[14][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 1.0), kwargs = {})
#   %mul_132 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %clamp_max_2), kwargs = {})
#   %add_99 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%_unsafe_index_2, %mul_132), kwargs = {})
#   %_unsafe_index_1 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%add_93, [None, None, %convert_element_type_67, %clamp_max_1]), kwargs = {})
#   %_unsafe_index : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten._unsafe_index.Tensor](args = (%add_93, [None, None, %convert_element_type_67, %convert_element_type_69]), kwargs = {})
#   %sub_37 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%_unsafe_index_1, %_unsafe_index), kwargs = {})
#   %mul_131 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %clamp_max_2), kwargs = {})
#   %add_98 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%_unsafe_index, %mul_131), kwargs = {})
#   %sub_40 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_99, %add_98), kwargs = {})
#   %sub_39 : Tensor "f32[14, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %convert_element_type_67), kwargs = {})
#   %clamp_min_3 : Tensor "f32[14, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%sub_39, 0.0), kwargs = {})
#   %clamp_max_3 : Tensor "f32[14, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_3, 1.0), kwargs = {})
#   %mul_133 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %clamp_max_3), kwargs = {})
#   %add_100 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_98, %mul_133), kwargs = {})
#   %mul_134 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_100, 0.5), kwargs = {})
#   %mul_135 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_100, 0.7071067811865476), kwargs = {})
#   %erf_18 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_135,), kwargs = {})
#   %add_101 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_18, 1), kwargs = {})
#   %mul_136 : Tensor "f32[1, 1024, 14, 14][200704, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_134, %add_101), kwargs = {})
#   return %mul_132,%sub_40,%add_100,%mul_136
triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24 = async_compile.triton('triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1605632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 200704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 14336
    x1 = ((xindex // 1024) % 14)
    x0 = (xindex % 1024)
    x3 = xindex
    tmp0 = (x2).to(tl.float32)
    tmp1 = tl.full([1], 0.5, tl.float32)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2 * tmp1
    tmp4 = tmp3 - tmp1
    tmp5 = tl.full([1], 0.0, tl.float32)
    tmp6 = tl.maximum(tmp4, tmp5, tl.PropagateNan.ALL)
    tmp7 = tmp6.to(tl.int32)
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full([1], 6, tl.int64)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = (x1).to(tl.float32)
    tmp13 = tmp12 + tmp1
    tmp14 = tmp13 * tmp1
    tmp15 = tmp14 - tmp1
    tmp16 = tl.maximum(tmp15, tmp5, tl.PropagateNan.ALL)
    tmp17 = tmp16.to(tl.int32)
    tmp18 = tmp17 + tmp8
    tmp19 = tl.minimum(tmp18, tmp10, tl.PropagateNan.ALL)
    tmp20 = tl.load(in_ptr0 + (x0 + 1024*tmp19 + 7168*tmp11), None)
    tmp21 = tl.load(in_ptr0 + (x0 + 1024*tmp17 + 7168*tmp11), None)
    tmp22 = tmp20 - tmp21
    tmp23 = (tmp12).to(tl.float32)
    tmp24 = tmp23 + tmp1
    tmp25 = tmp24 * tmp1
    tmp26 = tmp25 - tmp1
    tmp27 = tl.maximum(tmp26, tmp5, tl.PropagateNan.ALL)
    tmp28 = tmp27.to(tl.int32)
    tmp29 = tmp28.to(tl.float32)
    tmp30 = tmp27 - tmp29
    tmp31 = tl.maximum(tmp30, tmp5, tl.PropagateNan.ALL)
    tmp32 = tl.full([1], 1.0, tl.float32)
    tmp33 = tl.minimum(tmp31, tmp32, tl.PropagateNan.ALL)
    tmp34 = tmp22 * tmp33
    tmp35 = tmp21 + tmp34
    tmp36 = tl.load(in_ptr0 + (x0 + 1024*tmp17 + 7168*tmp7), None)
    tmp37 = tl.load(in_ptr0 + (x0 + 1024*tmp19 + 7168*tmp7), None)
    tmp38 = tmp37 - tmp36
    tmp39 = tmp38 * tmp33
    tmp40 = tmp36 + tmp39
    tmp41 = tmp35 - tmp40
    tmp42 = (tmp0).to(tl.float32)
    tmp43 = tmp42 + tmp1
    tmp44 = tmp43 * tmp1
    tmp45 = tmp44 - tmp1
    tmp46 = tl.maximum(tmp45, tmp5, tl.PropagateNan.ALL)
    tmp47 = tmp46.to(tl.int32)
    tmp48 = tmp47.to(tl.float32)
    tmp49 = tmp46 - tmp48
    tmp50 = tl.maximum(tmp49, tmp5, tl.PropagateNan.ALL)
    tmp51 = tl.minimum(tmp50, tmp32, tl.PropagateNan.ALL)
    tmp52 = tmp41 * tmp51
    tmp53 = tmp40 + tmp52
    tmp54 = tmp53 * tmp1
    tmp55 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp56 = tmp53 * tmp55
    tmp57 = libdevice.erf(tmp56)
    tmp58 = tmp57 + tmp32
    tmp59 = tmp54 * tmp58
    tl.store(in_out_ptr0 + (x3), tmp59, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/r4/cr4rsp4unr5ha2sjcd2f45mqwudcsos6y3eutijffqqdu5cynzzz.py
# Topologically Sorted Source Nodes: [local_q, pool_q, q_2], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add]
# Source node to ATen node mapping:
#   local_q => convolution_51
#   pool_q => avg_pool2d
#   q_2 => add_148
# Graph fragment:
#   %buf147 : Tensor "f32[1, 96, 7, 7][4704, 1, 672, 96]cuda:0" = PlaceHolder[target=buf147]
#   %arg306_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg306_1]
#   %add_145 : Tensor "f32[1, 96, 14, 14][18816, 1, 1344, 96]cuda:0" = PlaceHolder[target=add_145]
#   %convolution_51 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg305_1, %arg306_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96), kwargs = {})
#   %avg_pool2d : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.avg_pool2d.default](args = (%add_145, [1, 1], [2, 2]), kwargs = {})
#   %add_148 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_51, %avg_pool2d), kwargs = {})
#   return %add_148
triton_poi_fused_add_avg_pool2d_convolution_25 = async_compile.triton('triton_poi_fused_add_avg_pool2d_convolution_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_avg_pool2d_convolution_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 75648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_avg_pool2d_convolution_25(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4704
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 96)
    x1 = ((xindex // 96) % 7)
    x2 = xindex // 672
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0 + 192*x1 + 2688*x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tl.full([1], 1.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tmp2 + tmp5
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/n3/cn347gukbsziow3kezqcoosl3m4dywxx4hvfsyssw6kqozlcqa5i.py
# Topologically Sorted Source Nodes: [local_q, pool_q, q_2, x_156, x_157], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   local_q => convolution_51
#   pool_q => avg_pool2d
#   q_2 => add_148
#   x_156 => convolution_52
#   x_157 => add_149, add_150, mul_190, mul_191, rsqrt_47, sub_63, unsqueeze_376, unsqueeze_377, unsqueeze_378, unsqueeze_379, unsqueeze_380, unsqueeze_381, unsqueeze_382, unsqueeze_383
# Graph fragment:
#   %buf149 : Tensor "f32[1, 128, 7, 7][6272, 1, 896, 128]cuda:0" = PlaceHolder[target=buf149]
#   %arg308_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg308_1]
#   %arg309_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg309_1]
#   %arg310_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg310_1]
#   %arg311_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg311_1]
#   %arg312_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg312_1]
#   %convolution_51 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg305_1, %arg306_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 96), kwargs = {})
#   %avg_pool2d : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.avg_pool2d.default](args = (%add_145, [1, 1], [2, 2]), kwargs = {})
#   %add_148 : Tensor "f32[1, 96, 7, 7][4704, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_51, %avg_pool2d), kwargs = {})
#   %convolution_52 : Tensor "f32[1, 128, 7, 7][6272, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_148, %arg307_1, %arg308_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_376 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg309_1, -1), kwargs = {})
#   %unsqueeze_377 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_376, -1), kwargs = {})
#   %sub_63 : Tensor "f32[1, 128, 7, 7][6272, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_52, %unsqueeze_377), kwargs = {})
#   %add_149 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg310_1, 1e-05), kwargs = {})
#   %rsqrt_47 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_149,), kwargs = {})
#   %unsqueeze_378 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_47, -1), kwargs = {})
#   %unsqueeze_379 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_378, -1), kwargs = {})
#   %mul_190 : Tensor "f32[1, 128, 7, 7][6272, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_63, %unsqueeze_379), kwargs = {})
#   %unsqueeze_380 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg311_1, -1), kwargs = {})
#   %unsqueeze_381 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_380, -1), kwargs = {})
#   %mul_191 : Tensor "f32[1, 128, 7, 7][6272, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_190, %unsqueeze_381), kwargs = {})
#   %unsqueeze_382 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg312_1, -1), kwargs = {})
#   %unsqueeze_383 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_382, -1), kwargs = {})
#   %add_150 : Tensor "f32[1, 128, 7, 7][6272, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_191, %unsqueeze_383), kwargs = {})
#   return %add_150
triton_poi_fused__native_batch_norm_legit_no_training_add_avg_pool2d_convolution_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_avg_pool2d_convolution_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_avg_pool2d_convolution_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 25088, 'x': 52736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_avg_pool2d_convolution_26(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 128
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 128*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 49*y0), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2d/c2dyy35fngbqih4ztmtjnqa2uvpyiwqamjqlpktjkjphhxgqowl7.py
# Topologically Sorted Source Nodes: [x_158, x_159], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_158 => convolution_53
#   x_159 => add_151, add_152, mul_192, mul_193, rsqrt_48, sub_64, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
# Graph fragment:
#   %buf150 : Tensor "f32[1, 128, 14, 14][25088, 1, 1792, 128]cuda:0" = PlaceHolder[target=buf150]
#   %arg314_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg314_1]
#   %arg315_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg315_1]
#   %arg316_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg316_1]
#   %arg317_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg317_1]
#   %arg318_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg318_1]
#   %convolution_53 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg313_1, %arg314_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg315_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_64 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_53, %unsqueeze_385), kwargs = {})
#   %add_151 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg316_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_151,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_192 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_64, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg317_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_193 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_192, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg318_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_152 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_193, %unsqueeze_391), kwargs = {})
#   return %add_152
triton_poi_fused__native_batch_norm_legit_no_training_convolution_27 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 100352, 'x': 203264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 128
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 128*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 196*y0), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kd/ckde5tdaxr2wwscmn24fn6zwwimb7ozzta7tyctpwvvmy6mff33k.py
# Topologically Sorted Source Nodes: [matmul_4, attn_10, attn_11, attn_12], Original ATen: [aten.view, aten.mul, aten.add, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_10 => mul_198
#   attn_11 => add_157
#   attn_12 => div_2, exp_default_2, sub_tensor_2
#   matmul_4 => view_41
# Graph fragment:
#   %bmm_4 : Tensor "f32[8, 49, 196][9604, 196, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %arg331_1 : Tensor "f32[8, 49, 196][9604, 196, 1]cuda:0" = PlaceHolder[target=arg331_1]
#   %getitem_4 : Tensor "f32[1, 8, 49, 1][392, 49, 1, 392]cuda:0" = PlaceHolder[target=getitem_4]
#   %getitem_5 : Tensor "f32[1, 8, 49, 1][392, 49, 1, 392]cuda:0" = PlaceHolder[target=getitem_5]
#   %view_41 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1, 8, 49, 196]), kwargs = {})
#   %mul_198 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_41, 0.25), kwargs = {})
#   %add_157 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_198, %arg331_1), kwargs = {})
#   %prepare_softmax_online_default_2 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_157, -1), kwargs = {})
#   %sub_tensor_2 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_157, %getitem_4), kwargs = {})
#   %exp_default_2 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_2,), kwargs = {})
#   %div_2 : Tensor "f32[1, 8, 49, 196][76832, 9604, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_2, %getitem_5), kwargs = {})
#   return %getitem_4,%getitem_5,%expand_10
triton_per_fused__softmax_add_mul_prepare_softmax_online_view_28 = async_compile.triton('triton_per_fused__softmax_add_mul_prepare_softmax_online_view_28', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_add_mul_prepare_softmax_online_view_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1229312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_add_mul_prepare_softmax_online_view_28(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 392
    r0_numel = 196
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 196*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr0 + (r0_1 + 196*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 0.25, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, float("-inf"))
    tmp10 = triton_helpers.fmax2(tmp9, 1)[:, None].to(tl.float32)
    tmp11 = tmp5 - tmp10
    tmp12 = libdevice.exp(tmp11)
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tmp17 = tmp4 - tmp10
    tmp18 = libdevice.exp(tmp17)
    tmp19 = (tmp18 / tmp16)
    tl.store(in_out_ptr0 + (r0_1 + 196*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uz/cuzqoeuqkvgwwf5wtyzv44o7p65d7ieifdrterqo3ognamwrj7tf.py
# Topologically Sorted Source Nodes: [x_160, x_161, x_162], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_160 => convolution_54
#   x_161 => add_153, add_154, mul_194, mul_195, rsqrt_49, sub_65, unsqueeze_392, unsqueeze_393, unsqueeze_394, unsqueeze_395, unsqueeze_396, unsqueeze_397, unsqueeze_398, unsqueeze_399
#   x_162 => convolution_55
# Graph fragment:
#   %buf156 : Tensor "f32[1, 512, 14, 14][100352, 1, 7168, 512]cuda:0" = PlaceHolder[target=buf156]
#   %arg320_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg320_1]
#   %arg321_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg321_1]
#   %arg322_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg322_1]
#   %arg323_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg323_1]
#   %arg324_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg324_1]
#   %add_154 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0" = PlaceHolder[target=add_154]
#   %convolution_54 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg319_1, %arg320_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_392 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg321_1, -1), kwargs = {})
#   %unsqueeze_393 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_392, -1), kwargs = {})
#   %sub_65 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_54, %unsqueeze_393), kwargs = {})
#   %add_153 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg322_1, 1e-05), kwargs = {})
#   %rsqrt_49 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_153,), kwargs = {})
#   %unsqueeze_394 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_49, -1), kwargs = {})
#   %unsqueeze_395 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_394, -1), kwargs = {})
#   %mul_194 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_395), kwargs = {})
#   %unsqueeze_396 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg323_1, -1), kwargs = {})
#   %unsqueeze_397 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_396, -1), kwargs = {})
#   %mul_195 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_194, %unsqueeze_397), kwargs = {})
#   %unsqueeze_398 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg324_1, -1), kwargs = {})
#   %unsqueeze_399 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_398, -1), kwargs = {})
#   %add_154 : Tensor "f32[1, 512, 14, 14][100352, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_195, %unsqueeze_399), kwargs = {})
#   %convolution_55 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_154, %arg325_1, %arg326_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 512), kwargs = {})
#   return %add_154,%buf160
triton_poi_fused__native_batch_norm_legit_no_training_convolution_29 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1204224, 'x': 813056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_29(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 512*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (y0), ymask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (y0), ymask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr4 + (y0), ymask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr5 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x1 + 196*y0), tmp13, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 512*x1), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s2/cs2bbnpk37qherbjmwneusocs5zdqqf44sls47ctqmh7gyhpf2xk.py
# Topologically Sorted Source Nodes: [matmul_5, x_164, reshape_11, x_162, x_163, x_165, x_166], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
# Source node to ATen node mapping:
#   matmul_5 => view_44
#   reshape_11 => clone_2, view_45
#   x_162 => convolution_55
#   x_163 => add_155, add_156, mul_196, mul_197, rsqrt_50, sub_66, unsqueeze_400, unsqueeze_401, unsqueeze_402, unsqueeze_403, unsqueeze_404, unsqueeze_405, unsqueeze_406, unsqueeze_407
#   x_164 => permute_11
#   x_165 => add_158
#   x_166 => add_159, erf_24, mul_199, mul_200, mul_201
# Graph fragment:
#   %bmm_5 : Tensor "f32[8, 49, 64][3136, 64, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %buf161 : Tensor "f32[1, 512, 7, 7][25088, 1, 3584, 512]cuda:0" = PlaceHolder[target=buf161]
#   %arg326_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg327_1]
#   %arg328_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %arg329_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg329_1]
#   %arg330_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg330_1]
#   %add_158 : Tensor "f32[1, 512, 7, 7][25088, 1, 3584, 512]cuda:0" = PlaceHolder[target=add_158]
#   %view_44 : Tensor "f32[1, 8, 49, 64][25088, 3136, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [1, 8, 49, 64]), kwargs = {})
#   %permute_11 : Tensor "f32[1, 8, 64, 49][25088, 3136, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_44, [0, 1, 3, 2]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 8, 64, 49][25088, 3136, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_11,), kwargs = {memory_format: torch.contiguous_format})
#   %view_45 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 512, 7, 7]), kwargs = {})
#   %convolution_55 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_154, %arg325_1, %arg326_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 512), kwargs = {})
#   %unsqueeze_400 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg327_1, -1), kwargs = {})
#   %unsqueeze_401 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_400, -1), kwargs = {})
#   %sub_66 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_55, %unsqueeze_401), kwargs = {})
#   %add_155 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg328_1, 1e-05), kwargs = {})
#   %rsqrt_50 : Tensor "f32[512][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_155,), kwargs = {})
#   %unsqueeze_402 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_50, -1), kwargs = {})
#   %unsqueeze_403 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_402, -1), kwargs = {})
#   %mul_196 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_66, %unsqueeze_403), kwargs = {})
#   %unsqueeze_404 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg329_1, -1), kwargs = {})
#   %unsqueeze_405 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_404, -1), kwargs = {})
#   %mul_197 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_196, %unsqueeze_405), kwargs = {})
#   %unsqueeze_406 : Tensor "f32[512, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg330_1, -1), kwargs = {})
#   %unsqueeze_407 : Tensor "f32[512, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_406, -1), kwargs = {})
#   %add_156 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_197, %unsqueeze_407), kwargs = {})
#   %add_158 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_45, %add_156), kwargs = {})
#   %mul_199 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_158, 0.5), kwargs = {})
#   %mul_200 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_158, 0.7071067811865476), kwargs = {})
#   %erf_24 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_200,), kwargs = {})
#   %add_159 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_24, 1), kwargs = {})
#   %mul_201 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_199, %add_159), kwargs = {})
#   return %add_158,%mul_201
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_30 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 411648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25088
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
    x1 = xindex // 512
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (64*x1 + 3136*(x0 // 64) + ((x0 % 64))), xmask)
    tmp1 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp15 = tmp0 + tmp14
    tmp16 = tl.full([1], 0.5, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp19 = tmp15 * tmp18
    tmp20 = libdevice.erf(tmp19)
    tmp21 = tl.full([1], 1.0, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = tmp17 * tmp22
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gv/cgvgqi6cnpqudy2cbwjpu35inqtbgdbqftpg322f4b7sin5p5wer.py
# Topologically Sorted Source Nodes: [x_154], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_154 => convolution_50
# Graph fragment:
#   %arg299_1 : Tensor "f32[176, 96, 3, 3][864, 9, 3, 1]cuda:0" = PlaceHolder[target=arg299_1]
#   %convolution_50 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg299_1, %arg300_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf165
triton_poi_fused_convolution_31 = async_compile.triton('triton_poi_fused_convolution_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32768, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1216512, 'x': 608256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_31(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 16896
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 96)
    y1 = yindex // 96
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 96*x2 + 864*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gr/cgrbswf7nkoomce6zhpmpxuscvphqblyu7zayteg5rgjwhbihlfc.py
# Topologically Sorted Source Nodes: [x_166, x_167, x_168, x_154, x_155, x_169], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   x_154 => convolution_50
#   x_155 => add_146, add_147, mul_188, mul_189, rsqrt_46, sub_62, unsqueeze_368, unsqueeze_369, unsqueeze_370, unsqueeze_371, unsqueeze_372, unsqueeze_373, unsqueeze_374, unsqueeze_375
#   x_166 => add_159, erf_24, mul_199, mul_200, mul_201
#   x_167 => convolution_56
#   x_168 => add_160, add_161, mul_202, mul_203, rsqrt_51, sub_68, unsqueeze_408, unsqueeze_409, unsqueeze_410, unsqueeze_411, unsqueeze_412, unsqueeze_413, unsqueeze_414, unsqueeze_415
#   x_169 => add_162
# Graph fragment:
#   %buf164 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=buf164]
#   %arg333_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg333_1]
#   %arg334_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg334_1]
#   %arg335_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg335_1]
#   %arg336_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg336_1]
#   %arg337_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg337_1]
#   %buf166 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=buf166]
#   %arg300_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg300_1]
#   %arg301_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg301_1]
#   %arg302_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg302_1]
#   %arg303_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg303_1]
#   %arg304_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg304_1]
#   %mul_199 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_158, 0.5), kwargs = {})
#   %mul_200 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_158, 0.7071067811865476), kwargs = {})
#   %erf_24 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_200,), kwargs = {})
#   %add_159 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_24, 1), kwargs = {})
#   %mul_201 : Tensor "f32[1, 512, 7, 7][25088, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_199, %add_159), kwargs = {})
#   %convolution_56 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_201, %arg332_1, %arg333_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_408 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg334_1, -1), kwargs = {})
#   %unsqueeze_409 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_408, -1), kwargs = {})
#   %sub_68 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_56, %unsqueeze_409), kwargs = {})
#   %add_160 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg335_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_160,), kwargs = {})
#   %unsqueeze_410 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_411 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, -1), kwargs = {})
#   %mul_202 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_68, %unsqueeze_411), kwargs = {})
#   %unsqueeze_412 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg336_1, -1), kwargs = {})
#   %unsqueeze_413 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_412, -1), kwargs = {})
#   %mul_203 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_202, %unsqueeze_413), kwargs = {})
#   %unsqueeze_414 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg337_1, -1), kwargs = {})
#   %unsqueeze_415 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_414, -1), kwargs = {})
#   %add_161 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_203, %unsqueeze_415), kwargs = {})
#   %convolution_50 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_145, %arg299_1, %arg300_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_368 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg301_1, -1), kwargs = {})
#   %unsqueeze_369 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, -1), kwargs = {})
#   %sub_62 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_50, %unsqueeze_369), kwargs = {})
#   %add_146 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg302_1, 1e-05), kwargs = {})
#   %rsqrt_46 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_146,), kwargs = {})
#   %unsqueeze_370 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_46, -1), kwargs = {})
#   %unsqueeze_371 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, -1), kwargs = {})
#   %mul_188 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_62, %unsqueeze_371), kwargs = {})
#   %unsqueeze_372 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg303_1, -1), kwargs = {})
#   %unsqueeze_373 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_372, -1), kwargs = {})
#   %mul_189 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_188, %unsqueeze_373), kwargs = {})
#   %unsqueeze_374 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg304_1, -1), kwargs = {})
#   %unsqueeze_375 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_374, -1), kwargs = {})
#   %add_147 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_189, %unsqueeze_375), kwargs = {})
#   %add_162 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_161, %add_147), kwargs = {})
#   return %add_162
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 145024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8624
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 176)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr5 + (x2), xmask)
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp17 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp23 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp16 = tmp14 + tmp15
    tmp18 = tmp16 - tmp17
    tmp20 = tmp19 + tmp6
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp18 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tmp27 = tmp13 + tmp26
    tl.store(in_out_ptr0 + (x2), tmp27, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sn/csny3yeddqrnieltba3vfivbbcshp2tknyx2dvwsexr5jaumnd7d.py
# Topologically Sorted Source Nodes: [x_170, x_171, x_172], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x_170 => convolution_57
#   x_171 => add_163, add_164, mul_204, mul_205, rsqrt_52, sub_69, unsqueeze_416, unsqueeze_417, unsqueeze_418, unsqueeze_419, unsqueeze_420, unsqueeze_421, unsqueeze_422, unsqueeze_423
#   x_172 => add_165, erf_25, mul_206, mul_207, mul_208
# Graph fragment:
#   %buf168 : Tensor "f32[1, 704, 7, 7][34496, 1, 4928, 704]cuda:0" = PlaceHolder[target=buf168]
#   %arg339_1 : Tensor "f32[704][1]cuda:0" = PlaceHolder[target=arg339_1]
#   %arg340_1 : Tensor "f32[704][1]cuda:0" = PlaceHolder[target=arg340_1]
#   %arg341_1 : Tensor "f32[704][1]cuda:0" = PlaceHolder[target=arg341_1]
#   %arg342_1 : Tensor "f32[704][1]cuda:0" = PlaceHolder[target=arg342_1]
#   %arg343_1 : Tensor "f32[704][1]cuda:0" = PlaceHolder[target=arg343_1]
#   %add_164 : Tensor "f32[1, 704, 7, 7][34496, 1, 4928, 704]cuda:0" = PlaceHolder[target=add_164]
#   %convolution_57 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_162, %arg338_1, %arg339_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_416 : Tensor "f32[704, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg340_1, -1), kwargs = {})
#   %unsqueeze_417 : Tensor "f32[704, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_416, -1), kwargs = {})
#   %sub_69 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_57, %unsqueeze_417), kwargs = {})
#   %add_163 : Tensor "f32[704][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg341_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[704][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_163,), kwargs = {})
#   %unsqueeze_418 : Tensor "f32[704, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_419 : Tensor "f32[704, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_418, -1), kwargs = {})
#   %mul_204 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_69, %unsqueeze_419), kwargs = {})
#   %unsqueeze_420 : Tensor "f32[704, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg342_1, -1), kwargs = {})
#   %unsqueeze_421 : Tensor "f32[704, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_420, -1), kwargs = {})
#   %mul_205 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_204, %unsqueeze_421), kwargs = {})
#   %unsqueeze_422 : Tensor "f32[704, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg343_1, -1), kwargs = {})
#   %unsqueeze_423 : Tensor "f32[704, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_422, -1), kwargs = {})
#   %add_164 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_205, %unsqueeze_423), kwargs = {})
#   %mul_206 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_164, 0.5), kwargs = {})
#   %mul_207 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_164, 0.7071067811865476), kwargs = {})
#   %erf_25 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_207,), kwargs = {})
#   %add_165 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_25, 1), kwargs = {})
#   %mul_208 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_206, %add_165), kwargs = {})
#   return %add_164,%mul_208
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 428032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 34496
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 704)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fy/cfyambprpwws2jxjlwk7a27qietibvdrxp7w7mpwgzmc6jkkkrat.py
# Topologically Sorted Source Nodes: [x_175, x_177, x_178, gamma_12, mul_15, x_180], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   gamma_12 => view_46
#   mul_15 => mul_216
#   x_175 => add_168, erf_26, mul_211, mul_212, mul_213
#   x_177 => convolution_59
#   x_178 => add_169, add_170, mul_214, mul_215, rsqrt_54, sub_71, unsqueeze_432, unsqueeze_433, unsqueeze_434, unsqueeze_435, unsqueeze_436, unsqueeze_437, unsqueeze_438, unsqueeze_439
#   x_180 => add_171
# Graph fragment:
#   %add_162 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=add_162]
#   %buf174 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=buf174]
#   %arg351_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg351_1]
#   %arg352_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg352_1]
#   %arg353_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg353_1]
#   %arg354_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg354_1]
#   %arg355_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg355_1]
#   %arg356_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg356_1]
#   %mul_211 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_167, 0.5), kwargs = {})
#   %mul_212 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_167, 0.7071067811865476), kwargs = {})
#   %erf_26 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_212,), kwargs = {})
#   %add_168 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_26, 1), kwargs = {})
#   %mul_213 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_211, %add_168), kwargs = {})
#   %convolution_59 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_213, %arg350_1, %arg351_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_432 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg352_1, -1), kwargs = {})
#   %unsqueeze_433 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_432, -1), kwargs = {})
#   %sub_71 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_59, %unsqueeze_433), kwargs = {})
#   %add_169 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg353_1, 1e-05), kwargs = {})
#   %rsqrt_54 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_169,), kwargs = {})
#   %unsqueeze_434 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_54, -1), kwargs = {})
#   %unsqueeze_435 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_434, -1), kwargs = {})
#   %mul_214 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_71, %unsqueeze_435), kwargs = {})
#   %unsqueeze_436 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg354_1, -1), kwargs = {})
#   %unsqueeze_437 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_436, -1), kwargs = {})
#   %mul_215 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_214, %unsqueeze_437), kwargs = {})
#   %unsqueeze_438 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg355_1, -1), kwargs = {})
#   %unsqueeze_439 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_438, -1), kwargs = {})
#   %add_170 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_215, %unsqueeze_439), kwargs = {})
#   %view_46 : Tensor "f32[1, 176, 1, 1][176, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg356_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_216 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_170, %view_46), kwargs = {})
#   %add_171 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_162, %mul_216), kwargs = {})
#   return %add_171
triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 142208}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8624
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 176)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp0 + tmp16
    tl.store(in_out_ptr0 + (x2), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/td/ctdzxgi643e4bhhr5wdc4jvekipg5dswln3hj7xx6oae5rddyeoy.py
# Topologically Sorted Source Nodes: [x_181, x_182, x_183], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
# Source node to ATen node mapping:
#   x_181 => convolution_60
#   x_182 => add_172, add_173, mul_217, mul_218, rsqrt_55, sub_72, unsqueeze_440, unsqueeze_441, unsqueeze_442, unsqueeze_443, unsqueeze_444, unsqueeze_445, unsqueeze_446, unsqueeze_447
#   x_183 => add_174, erf_27, mul_219, mul_220, mul_221
# Graph fragment:
#   %buf176 : Tensor "f32[1, 528, 7, 7][25872, 1, 3696, 528]cuda:0" = PlaceHolder[target=buf176]
#   %arg358_1 : Tensor "f32[528][1]cuda:0" = PlaceHolder[target=arg358_1]
#   %arg359_1 : Tensor "f32[528][1]cuda:0" = PlaceHolder[target=arg359_1]
#   %arg360_1 : Tensor "f32[528][1]cuda:0" = PlaceHolder[target=arg360_1]
#   %arg361_1 : Tensor "f32[528][1]cuda:0" = PlaceHolder[target=arg361_1]
#   %arg362_1 : Tensor "f32[528][1]cuda:0" = PlaceHolder[target=arg362_1]
#   %add_173 : Tensor "f32[1, 528, 7, 7][25872, 1, 3696, 528]cuda:0" = PlaceHolder[target=add_173]
#   %convolution_60 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_171, %arg357_1, %arg358_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_440 : Tensor "f32[528, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg359_1, -1), kwargs = {})
#   %unsqueeze_441 : Tensor "f32[528, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_440, -1), kwargs = {})
#   %sub_72 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_60, %unsqueeze_441), kwargs = {})
#   %add_172 : Tensor "f32[528][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg360_1, 1e-05), kwargs = {})
#   %rsqrt_55 : Tensor "f32[528][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_172,), kwargs = {})
#   %unsqueeze_442 : Tensor "f32[528, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_55, -1), kwargs = {})
#   %unsqueeze_443 : Tensor "f32[528, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_442, -1), kwargs = {})
#   %mul_217 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_72, %unsqueeze_443), kwargs = {})
#   %unsqueeze_444 : Tensor "f32[528, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg361_1, -1), kwargs = {})
#   %unsqueeze_445 : Tensor "f32[528, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_444, -1), kwargs = {})
#   %mul_218 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_217, %unsqueeze_445), kwargs = {})
#   %unsqueeze_446 : Tensor "f32[528, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg362_1, -1), kwargs = {})
#   %unsqueeze_447 : Tensor "f32[528, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_446, -1), kwargs = {})
#   %add_173 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_218, %unsqueeze_447), kwargs = {})
#   %mul_219 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_173, 0.5), kwargs = {})
#   %mul_220 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_173, 0.7071067811865476), kwargs = {})
#   %erf_27 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_220,), kwargs = {})
#   %add_174 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_27, 1), kwargs = {})
#   %mul_221 : Tensor "f32[1, 528, 7, 7][25872, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_219, %add_174), kwargs = {})
#   return %add_173,%mul_221
triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 321024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25872
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 528)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 - tmp3
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp4 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full([1], 0.5, tl.float32)
    tmp15 = tmp13 * tmp14
    tmp16 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp17 = tmp13 * tmp16
    tmp18 = libdevice.erf(tmp17)
    tmp19 = tl.full([1], 1.0, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = tmp15 * tmp20
    tl.store(in_out_ptr0 + (x2), tmp21, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qb/cqb6oztbjtlqg4sw3fj4cyao6rx6sxeoge434yckjl4nipmz2cah.py
# Topologically Sorted Source Nodes: [matmul_7, x_200, reshape_15, x_198, x_199, x_201, x_202], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
# Source node to ATen node mapping:
#   matmul_7 => view_56
#   reshape_15 => clone_3, view_57
#   x_198 => convolution_66
#   x_199 => add_187, add_188, mul_236, mul_237, rsqrt_61, sub_78, unsqueeze_488, unsqueeze_489, unsqueeze_490, unsqueeze_491, unsqueeze_492, unsqueeze_493, unsqueeze_494, unsqueeze_495
#   x_200 => permute_15
#   x_201 => add_190
#   x_202 => add_191, erf_29, mul_239, mul_240, mul_241
# Graph fragment:
#   %bmm_7 : Tensor "f32[8, 49, 128][6272, 128, 1]cuda:0" = PlaceHolder[target=bmm_7]
#   %buf200 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=buf200]
#   %arg395_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg395_1]
#   %arg396_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg396_1]
#   %arg397_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg397_1]
#   %arg398_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg398_1]
#   %arg399_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg399_1]
#   %add_190 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0" = PlaceHolder[target=add_190]
#   %view_56 : Tensor "f32[1, 8, 49, 128][50176, 6272, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_7, [1, 8, 49, 128]), kwargs = {})
#   %permute_15 : Tensor "f32[1, 8, 128, 49][50176, 6272, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [0, 1, 3, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 8, 128, 49][50176, 6272, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_15,), kwargs = {memory_format: torch.contiguous_format})
#   %view_57 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [1, 1024, 7, 7]), kwargs = {})
#   %convolution_66 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_186, %arg394_1, %arg395_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024), kwargs = {})
#   %unsqueeze_488 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg396_1, -1), kwargs = {})
#   %unsqueeze_489 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_488, -1), kwargs = {})
#   %sub_78 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_66, %unsqueeze_489), kwargs = {})
#   %add_187 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg397_1, 1e-05), kwargs = {})
#   %rsqrt_61 : Tensor "f32[1024][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_187,), kwargs = {})
#   %unsqueeze_490 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_61, -1), kwargs = {})
#   %unsqueeze_491 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_490, -1), kwargs = {})
#   %mul_236 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_78, %unsqueeze_491), kwargs = {})
#   %unsqueeze_492 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg398_1, -1), kwargs = {})
#   %unsqueeze_493 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_492, -1), kwargs = {})
#   %mul_237 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_236, %unsqueeze_493), kwargs = {})
#   %unsqueeze_494 : Tensor "f32[1024, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg399_1, -1), kwargs = {})
#   %unsqueeze_495 : Tensor "f32[1024, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_494, -1), kwargs = {})
#   %add_188 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_237, %unsqueeze_495), kwargs = {})
#   %add_190 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_57, %add_188), kwargs = {})
#   %mul_239 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_190, 0.5), kwargs = {})
#   %mul_240 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_190, 0.7071067811865476), kwargs = {})
#   %erf_29 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_240,), kwargs = {})
#   %add_191 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_29, 1), kwargs = {})
#   %mul_241 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_239, %add_191), kwargs = {})
#   return %add_190,%mul_241
triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 823296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1024)
    x1 = xindex // 1024
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (128*x1 + 6272*(x0 // 128) + ((x0 % 128))), xmask)
    tmp1 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp15 = tmp0 + tmp14
    tmp16 = tl.full([1], 0.5, tl.float32)
    tmp17 = tmp15 * tmp16
    tmp18 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp19 = tmp15 * tmp18
    tmp20 = libdevice.erf(tmp19)
    tmp21 = tl.full([1], 1.0, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = tmp17 * tmp22
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5m/c5mbotweanun6smk7numek4ztrnky4djqxcq4ggqg3pu5mwhgmg2.py
# Topologically Sorted Source Nodes: [x_236, x_238, x_239, gamma_17, mul_22, x_241, x_242, x_243], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add, aten.mean]
# Source node to ATen node mapping:
#   gamma_17 => view_71
#   mul_22 => mul_285
#   x_236 => add_223, erf_34, mul_280, mul_281, mul_282
#   x_238 => convolution_82
#   x_239 => add_224, add_225, mul_283, mul_284, rsqrt_73, sub_92, unsqueeze_584, unsqueeze_585, unsqueeze_586, unsqueeze_587, unsqueeze_588, unsqueeze_589, unsqueeze_590, unsqueeze_591
#   x_241 => add_226
#   x_242 => add_227, add_228, mul_286, mul_287, rsqrt_74, sub_93, unsqueeze_592, unsqueeze_593, unsqueeze_594, unsqueeze_595, unsqueeze_596, unsqueeze_597, unsqueeze_598, unsqueeze_599
#   x_243 => mean
# Graph fragment:
#   %add_217 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=add_217]
#   %buf240 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=buf240]
#   %arg480_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg480_1]
#   %arg481_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg481_1]
#   %arg482_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg482_1]
#   %arg483_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg483_1]
#   %arg484_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg484_1]
#   %arg485_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg485_1]
#   %arg486_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg486_1]
#   %sub_93 : Tensor "f32[1, 176, 7, 7][8624, 1, 1232, 176]cuda:0" = PlaceHolder[target=sub_93]
#   %arg487_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg487_1]
#   %arg488_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg488_1]
#   %arg489_1 : Tensor "f32[176][1]cuda:0" = PlaceHolder[target=arg489_1]
#   %buf242 : Tensor "f32[1, 176][176, 1]cuda:0" = PlaceHolder[target=buf242]
#   %mul_280 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_222, 0.5), kwargs = {})
#   %mul_281 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_222, 0.7071067811865476), kwargs = {})
#   %erf_34 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_281,), kwargs = {})
#   %add_223 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_34, 1), kwargs = {})
#   %mul_282 : Tensor "f32[1, 704, 7, 7][34496, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_280, %add_223), kwargs = {})
#   %convolution_82 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_282, %arg479_1, %arg480_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %unsqueeze_584 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg481_1, -1), kwargs = {})
#   %unsqueeze_585 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_584, -1), kwargs = {})
#   %sub_92 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_82, %unsqueeze_585), kwargs = {})
#   %add_224 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg482_1, 1e-05), kwargs = {})
#   %rsqrt_73 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_224,), kwargs = {})
#   %unsqueeze_586 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_73, -1), kwargs = {})
#   %unsqueeze_587 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_586, -1), kwargs = {})
#   %mul_283 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_92, %unsqueeze_587), kwargs = {})
#   %unsqueeze_588 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg483_1, -1), kwargs = {})
#   %unsqueeze_589 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_588, -1), kwargs = {})
#   %mul_284 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_283, %unsqueeze_589), kwargs = {})
#   %unsqueeze_590 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg484_1, -1), kwargs = {})
#   %unsqueeze_591 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_590, -1), kwargs = {})
#   %add_225 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_284, %unsqueeze_591), kwargs = {})
#   %view_71 : Tensor "f32[1, 176, 1, 1][176, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg485_1, [1, -1, 1, 1]), kwargs = {})
#   %mul_285 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_225, %view_71), kwargs = {})
#   %add_226 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_217, %mul_285), kwargs = {})
#   %unsqueeze_592 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg486_1, -1), kwargs = {})
#   %unsqueeze_593 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_592, -1), kwargs = {})
#   %sub_93 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_226, %unsqueeze_593), kwargs = {})
#   %add_227 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg487_1, 1e-05), kwargs = {})
#   %rsqrt_74 : Tensor "f32[176][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_227,), kwargs = {})
#   %unsqueeze_594 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_74, -1), kwargs = {})
#   %unsqueeze_595 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_594, -1), kwargs = {})
#   %mul_286 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_93, %unsqueeze_595), kwargs = {})
#   %unsqueeze_596 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg488_1, -1), kwargs = {})
#   %unsqueeze_597 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_596, -1), kwargs = {})
#   %mul_287 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_286, %unsqueeze_597), kwargs = {})
#   %unsqueeze_598 : Tensor "f32[176, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg489_1, -1), kwargs = {})
#   %unsqueeze_599 : Tensor "f32[176, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_598, -1), kwargs = {})
#   %add_228 : Tensor "f32[1, 176, 7, 7][8624, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_287, %unsqueeze_599), kwargs = {})
#   %mean : Tensor "f32[1, 176][176, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mean.dim](args = (%add_228, [2, 3]), kwargs = {})
#   return %sub_93,%buf242,%mean
triton_per_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mean_mul_view_37 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mean_mul_view_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mean_mul_view_37', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 77440, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mean_mul_view_37(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 176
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 176*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (x0 + 176*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp11 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp20 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr9 + (x0), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp5 = tmp3 - tmp4
    tmp7 = tl.full([1, 1], 1e-05, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = libdevice.rsqrt(tmp8)
    tmp10 = tmp5 * tmp9
    tmp12 = tmp10 * tmp11
    tmp14 = tmp12 + tmp13
    tmp16 = tmp14 * tmp15
    tmp17 = tmp0 + tmp16
    tmp19 = tmp17 - tmp18
    tmp21 = tmp20 + tmp7
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tmp19 * tmp22
    tmp25 = tmp23 * tmp24
    tmp27 = tmp25 + tmp26
    tmp28 = tl.broadcast_to(tmp27, [XBLOCK, R0_BLOCK])
    tmp30 = tl.where(r0_mask & xmask, tmp28, 0)
    tmp31 = tl.sum(tmp30, 1)[:, None].to(tl.float32)
    tmp32 = tl.full([1, 1], 49.0, tl.float32)
    tmp33 = (tmp31 / tmp32)
    tl.store(in_out_ptr1 + (x0), tmp33, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2p/c2pmsxc6aej3dpq6xsv5t3uhppvv2irmffou3xzuzoc7ftjv4ivk.py
# Topologically Sorted Source Nodes: [x_245, x_dist, add_30, x_246], Original ATen: [aten.addmm, aten.add, aten.div]
# Source node to ATen node mapping:
#   add_30 => add_229
#   x_245 => add_tensor_1
#   x_246 => div_5
#   x_dist => add_tensor
# Graph fragment:
#   %arg491_1 : Tensor "f32[1000][1]cuda:0" = PlaceHolder[target=arg491_1]
#   %mm_default_1 : Tensor "f32[1, 1000][1000, 1]cuda:0" = PlaceHolder[target=mm_default_1]
#   %arg493_1 : Tensor "f32[1000][1]cuda:0" = PlaceHolder[target=arg493_1]
#   %mm_default : Tensor "f32[1, 1000][1000, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_tensor_1 : Tensor "f32[1, 1000][1000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg491_1, %mm_default_1), kwargs = {})
#   %add_tensor : Tensor "f32[1, 1000][1000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg493_1, %mm_default), kwargs = {})
#   %add_229 : Tensor "f32[1, 1000][1000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_tensor_1, %add_tensor), kwargs = {})
#   %div_5 : Tensor "f32[1, 1000][1000, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_229, 2), kwargs = {})
#   return %div_5
triton_poi_fused_add_addmm_div_38 = async_compile.triton('triton_poi_fused_add_addmm_div_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_addmm_div_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 24000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_addmm_div_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp3 = tl.load(in_ptr1 + (x0), xmask)
    tmp4 = tl.load(in_ptr2 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp5 = tmp3 + tmp4
    tmp6 = tmp2 + tmp5
    tmp7 = tl.full([1], 0.5, tl.float32)
    tmp8 = tmp6 * tmp7
    tl.store(in_out_ptr0 + (x0), tmp8, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1 = args
        args.clear()
        assert_size_stride(arg2_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 50176, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (16, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((16, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 48, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 16, 112, 112), (200704, 1, 1792, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1, arg5_1, arg6_1), ((16, ), (16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            buf4 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [x, x_1, x_2], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_2.run(buf4, arg1_1, arg3_1, arg4_1, arg5_1, arg6_1, 200704, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            del arg5_1
            del arg6_1
            assert_size_stride(arg7_1, (32, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf5 = empty_strided_cuda((32, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [x_2, x_3], Original ATen: [aten.gelu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_gelu_3.run(arg7_1, buf5, 512, 9, stream=raw_stream0)
            del arg7_1
            # Topologically Sorted Source Nodes: [x_2, x_3], Original ATen: [aten.gelu, aten.convolution]
            buf6 = extern_kernels.convolution(buf4, buf5, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf6, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf4
            del buf5
            assert_size_stride_grouped((arg8_1, arg9_1, arg10_1, arg11_1, arg12_1), ((32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf7 = buf6; del buf6  # reuse
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [x_2, x_3, x_4, x_5], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_4.run(buf8, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, 100352, stream=raw_stream0)
            del arg10_1
            del arg11_1
            del arg12_1
            del arg8_1
            del arg9_1
            assert_size_stride(arg13_1, (128, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_5, x_6], Original ATen: [aten.gelu, aten.convolution]
            buf9 = extern_kernels.convolution(buf8, arg13_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf9, (1, 128, 56, 56), (401408, 1, 7168, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg13_1
            assert_size_stride_grouped((arg14_1, arg15_1, arg16_1, arg17_1, arg18_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf10 = buf9; del buf9  # reuse
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [x_5, x_6, x_7, x_8], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5.run(buf11, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, 401408, stream=raw_stream0)
            del arg14_1
            del arg15_1
            del arg16_1
            del arg17_1
            del arg18_1
            assert_size_stride(arg19_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_8, x_9], Original ATen: [aten.gelu, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg19_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf12, (1, 128, 56, 56), (401408, 1, 7168, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg19_1
            del buf11
            assert_size_stride_grouped((arg20_1, arg21_1, arg22_1, arg23_1, arg24_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf13 = buf12; del buf12  # reuse
            buf14 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [x_8, x_9, x_10, x_11], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5.run(buf14, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, 401408, stream=raw_stream0)
            del arg20_1
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            assert_size_stride(arg25_1, (32, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_11, x_13], Original ATen: [aten.gelu, aten.convolution]
            buf15 = extern_kernels.convolution(buf14, arg25_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf15, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            del buf14
            assert_size_stride_grouped((arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1), ((32, ), (32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf16 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [x_11, x_13, x_14, gamma, mul, x_16], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6.run(buf16, buf15, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, 100352, stream=raw_stream0)
            del arg26_1
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            del arg31_1
            del buf15
            assert_size_stride(arg32_1, (128, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_17], Original ATen: [aten.convolution]
            buf17 = extern_kernels.convolution(buf16, arg32_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf17, (1, 128, 56, 56), (401408, 1, 7168, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg32_1
            assert_size_stride_grouped((arg33_1, arg34_1, arg35_1, arg36_1, arg37_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf18 = buf17; del buf17  # reuse
            buf19 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [x_17, x_18, x_19], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5.run(buf19, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, 401408, stream=raw_stream0)
            del arg33_1
            del arg34_1
            del arg35_1
            del arg36_1
            del arg37_1
            assert_size_stride(arg38_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_19, x_20], Original ATen: [aten.gelu, aten.convolution]
            buf20 = extern_kernels.convolution(buf19, arg38_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf20, (1, 128, 56, 56), (401408, 1, 7168, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg38_1
            del buf19
            assert_size_stride_grouped((arg39_1, arg40_1, arg41_1, arg42_1, arg43_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf21 = buf20; del buf20  # reuse
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [x_19, x_20, x_21, x_22], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_5.run(buf22, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, 401408, stream=raw_stream0)
            del arg39_1
            del arg40_1
            del arg41_1
            del arg42_1
            del arg43_1
            assert_size_stride(arg44_1, (32, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_22, x_24], Original ATen: [aten.gelu, aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg44_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg44_1
            del buf22
            assert_size_stride_grouped((arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1), ((32, ), (32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_6.run(buf24, buf23, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, 100352, stream=raw_stream0)
            del arg45_1
            del arg46_1
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            assert_size_stride(arg51_1, (48, 32, 3, 3), (288, 9, 3, 1), 'input')
            buf25 = empty_strided_cuda((48, 32, 3, 3), (288, 1, 96, 32), torch.float32)
            # Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27, x_28], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_7.run(arg51_1, buf25, 1536, 9, stream=raw_stream0)
            del arg51_1
            # Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27, x_28], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            buf26 = extern_kernels.convolution(buf24, buf25, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf26, (1, 48, 28, 28), (37632, 1, 1344, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf25
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1, arg56_1), ((48, ), (48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = buf26; del buf26  # reuse
            # Topologically Sorted Source Nodes: [x_22, x_24, x_25, gamma_1, mul_1, x_27, x_28, x_29], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_8.run(buf27, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, 37632, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            del arg56_1
            assert_size_stride(arg57_1, (192, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_30], Original ATen: [aten.convolution]
            buf28 = extern_kernels.convolution(buf27, arg57_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf28, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg57_1
            assert_size_stride_grouped((arg58_1, arg59_1, arg60_1, arg61_1, arg62_1), ((192, ), (192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf29 = buf28; del buf28  # reuse
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [x_30, x_31, x_32], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9.run(buf30, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, 150528, stream=raw_stream0)
            del arg58_1
            del arg59_1
            del arg60_1
            del arg61_1
            del arg62_1
            assert_size_stride(arg63_1, (192, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_32, x_33], Original ATen: [aten.gelu, aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg63_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf31, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg63_1
            del buf30
            assert_size_stride_grouped((arg64_1, arg65_1, arg66_1, arg67_1, arg68_1), ((192, ), (192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf32 = buf31; del buf31  # reuse
            buf33 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [x_32, x_33, x_34, x_35], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9.run(buf33, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, 150528, stream=raw_stream0)
            del arg64_1
            del arg65_1
            del arg66_1
            del arg67_1
            del arg68_1
            assert_size_stride(arg69_1, (48, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_35, x_37], Original ATen: [aten.gelu, aten.convolution]
            buf34 = extern_kernels.convolution(buf33, arg69_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf34, (1, 48, 28, 28), (37632, 1, 1344, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg69_1
            del buf33
            assert_size_stride_grouped((arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1), ((48, ), (48, ), (48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf35 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [x_35, x_37, x_38, gamma_2, mul_2, x_40], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10.run(buf35, buf34, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, 37632, stream=raw_stream0)
            del arg70_1
            del arg71_1
            del arg72_1
            del arg73_1
            del arg74_1
            del arg75_1
            del buf34
            assert_size_stride(arg76_1, (192, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_41], Original ATen: [aten.convolution]
            buf36 = extern_kernels.convolution(buf35, arg76_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf36, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1, arg80_1, arg81_1), ((192, ), (192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf37 = buf36; del buf36  # reuse
            buf38 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [x_41, x_42, x_43], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9.run(buf38, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, 150528, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            del arg80_1
            del arg81_1
            assert_size_stride(arg82_1, (192, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_43, x_44], Original ATen: [aten.gelu, aten.convolution]
            buf39 = extern_kernels.convolution(buf38, arg82_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf39, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            del buf38
            assert_size_stride_grouped((arg83_1, arg84_1, arg85_1, arg86_1, arg87_1), ((192, ), (192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf40 = buf39; del buf39  # reuse
            buf41 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [x_43, x_44, x_45, x_46], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_9.run(buf41, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, 150528, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del arg85_1
            del arg86_1
            del arg87_1
            assert_size_stride(arg88_1, (48, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_46, x_48], Original ATen: [aten.gelu, aten.convolution]
            buf42 = extern_kernels.convolution(buf41, arg88_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf42, (1, 48, 28, 28), (37632, 1, 1344, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg88_1
            del buf41
            assert_size_stride_grouped((arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1), ((48, ), (48, ), (48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_10.run(buf43, buf42, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, 37632, stream=raw_stream0)
            del arg89_1
            del arg90_1
            del arg91_1
            del arg92_1
            del arg93_1
            del arg94_1
            del buf42
            assert_size_stride(arg95_1, (96, 48, 3, 3), (432, 9, 3, 1), 'input')
            buf44 = empty_strided_cuda((96, 48, 3, 3), (432, 1, 144, 48), torch.float32)
            # Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51, x_52], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_11.run(arg95_1, buf44, 4608, 9, stream=raw_stream0)
            del arg95_1
            # Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51, x_52], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            buf45 = extern_kernels.convolution(buf43, buf44, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del buf43
            del buf44
            assert_size_stride_grouped((arg96_1, arg97_1, arg98_1, arg99_1, arg100_1), ((96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf46 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [x_46, x_48, x_49, gamma_3, mul_3, x_51, x_52, x_53], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_12.run(buf46, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, 18816, stream=raw_stream0)
            del arg100_1
            del arg96_1
            del arg97_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg101_1, (384, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_54], Original ATen: [aten.convolution]
            buf47 = extern_kernels.convolution(buf46, arg101_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf47, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg101_1
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1, arg105_1, arg106_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            buf49 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [x_54, x_55, x_56], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf49, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, 75264, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del arg104_1
            del arg105_1
            del arg106_1
            assert_size_stride(arg107_1, (384, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_56, x_57], Original ATen: [aten.gelu, aten.convolution]
            buf50 = extern_kernels.convolution(buf49, arg107_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf50, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg107_1
            del buf49
            assert_size_stride_grouped((arg108_1, arg109_1, arg110_1, arg111_1, arg112_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf51 = buf50; del buf50  # reuse
            buf52 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [x_56, x_57, x_58, x_59], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf52, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, 75264, stream=raw_stream0)
            del arg108_1
            del arg109_1
            del arg110_1
            del arg111_1
            del arg112_1
            assert_size_stride(arg113_1, (96, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_59, x_61], Original ATen: [aten.gelu, aten.convolution]
            buf53 = extern_kernels.convolution(buf52, arg113_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf53, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            del buf52
            assert_size_stride_grouped((arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf54 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [x_59, x_61, x_62, gamma_4, mul_4, x_64], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf54, buf53, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, 18816, stream=raw_stream0)
            del arg114_1
            del arg115_1
            del arg116_1
            del arg117_1
            del arg118_1
            del arg119_1
            del buf53
            assert_size_stride(arg120_1, (288, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_65], Original ATen: [aten.convolution]
            buf55 = extern_kernels.convolution(buf54, arg120_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf55, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg120_1
            assert_size_stride_grouped((arg121_1, arg122_1, arg123_1, arg124_1, arg125_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf56 = buf55; del buf55  # reuse
            buf57 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [x_65, x_66, x_67], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf57, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, 56448, stream=raw_stream0)
            del arg121_1
            del arg122_1
            del arg123_1
            del arg124_1
            del arg125_1
            assert_size_stride(arg126_1, (288, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_67, x_68], Original ATen: [aten.gelu, aten.convolution]
            buf58 = extern_kernels.convolution(buf57, arg126_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=288, bias=None)
            assert_tensor_metadata(buf58, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg126_1
            del buf57
            assert_size_stride_grouped((arg127_1, arg128_1, arg129_1, arg130_1, arg131_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf59 = buf58; del buf58  # reuse
            buf60 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [x_67, x_68, x_69, x_70], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf60, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, 56448, stream=raw_stream0)
            del arg127_1
            del arg128_1
            del arg129_1
            del arg130_1
            del arg131_1
            assert_size_stride(arg132_1, (96, 288, 1, 1), (288, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_70, x_72], Original ATen: [aten.gelu, aten.convolution]
            buf61 = extern_kernels.convolution(buf60, arg132_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf61, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg132_1
            del buf60
            assert_size_stride_grouped((arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [x_70, x_72, x_73, gamma_5, mul_5, x_75], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf62, buf61, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, 18816, stream=raw_stream0)
            del arg133_1
            del arg134_1
            del arg135_1
            del arg136_1
            del arg137_1
            del arg138_1
            del buf61
            assert_size_stride(arg139_1, (288, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_76], Original ATen: [aten.convolution]
            buf63 = extern_kernels.convolution(buf62, arg139_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf63, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg139_1
            assert_size_stride_grouped((arg140_1, arg141_1, arg142_1, arg143_1, arg144_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf64 = buf63; del buf63  # reuse
            buf65 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [x_76, x_77, x_78], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf65, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, 56448, stream=raw_stream0)
            del arg140_1
            del arg141_1
            del arg142_1
            del arg143_1
            del arg144_1
            assert_size_stride(arg145_1, (288, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_78, x_79], Original ATen: [aten.gelu, aten.convolution]
            buf66 = extern_kernels.convolution(buf65, arg145_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=288, bias=None)
            assert_tensor_metadata(buf66, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg145_1
            del buf65
            assert_size_stride_grouped((arg146_1, arg147_1, arg148_1, arg149_1, arg150_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf67 = buf66; del buf66  # reuse
            buf68 = buf67; del buf67  # reuse
            # Topologically Sorted Source Nodes: [x_78, x_79, x_80, x_81], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf68, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, 56448, stream=raw_stream0)
            del arg146_1
            del arg147_1
            del arg148_1
            del arg149_1
            del arg150_1
            assert_size_stride(arg151_1, (96, 288, 1, 1), (288, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_81, x_83], Original ATen: [aten.gelu, aten.convolution]
            buf69 = extern_kernels.convolution(buf68, arg151_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf69, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg151_1
            del buf68
            assert_size_stride_grouped((arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [x_81, x_83, x_84, gamma_6, mul_6, x_86], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf70, buf69, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, 18816, stream=raw_stream0)
            del arg152_1
            del arg153_1
            del arg154_1
            del arg155_1
            del arg156_1
            del arg157_1
            del buf69
            assert_size_stride(arg158_1, (288, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_87], Original ATen: [aten.convolution]
            buf71 = extern_kernels.convolution(buf70, arg158_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf71, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg158_1
            assert_size_stride_grouped((arg159_1, arg160_1, arg161_1, arg162_1, arg163_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf72 = buf71; del buf71  # reuse
            buf73 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [x_87, x_88, x_89], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf73, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, 56448, stream=raw_stream0)
            del arg159_1
            del arg160_1
            del arg161_1
            del arg162_1
            del arg163_1
            assert_size_stride(arg164_1, (288, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_89, x_90], Original ATen: [aten.gelu, aten.convolution]
            buf74 = extern_kernels.convolution(buf73, arg164_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=288, bias=None)
            assert_tensor_metadata(buf74, (1, 288, 14, 14), (56448, 1, 4032, 288), torch.float32, 'torch.ops.aten.convolution.default')
            del arg164_1
            del buf73
            assert_size_stride_grouped((arg165_1, arg166_1, arg167_1, arg168_1, arg169_1), ((288, ), (288, ), (288, ), (288, ), (288, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf75 = buf74; del buf74  # reuse
            buf76 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [x_89, x_90, x_91, x_92], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_15.run(buf76, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, 56448, stream=raw_stream0)
            del arg165_1
            del arg166_1
            del arg167_1
            del arg168_1
            del arg169_1
            assert_size_stride(arg170_1, (96, 288, 1, 1), (288, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_92, x_94], Original ATen: [aten.gelu, aten.convolution]
            buf77 = extern_kernels.convolution(buf76, arg170_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf77, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg170_1
            del buf76
            assert_size_stride_grouped((arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf78 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [x_92, x_94, x_95, gamma_7, mul_7, x_97], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf78, buf77, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, 18816, stream=raw_stream0)
            del arg171_1
            del arg172_1
            del arg173_1
            del arg174_1
            del arg175_1
            del arg176_1
            del buf77
            assert_size_stride(arg177_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_98], Original ATen: [aten.convolution]
            buf79 = extern_kernels.convolution(buf78, arg177_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf79, (1, 96, 7, 7), (4704, 1, 672, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg177_1
            assert_size_stride_grouped((arg178_1, arg179_1, arg180_1, arg181_1, arg182_1), ((96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf80 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [x_98, x_99], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_16.run(buf80, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, 4704, stream=raw_stream0)
            del arg178_1
            del arg179_1
            del arg180_1
            del arg181_1
            del arg182_1
            assert_size_stride(arg183_1, (256, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_100], Original ATen: [aten.convolution]
            buf81 = extern_kernels.convolution(buf80, arg183_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf81, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg183_1
            assert_size_stride(arg189_1, (256, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_102], Original ATen: [aten.convolution]
            buf82 = extern_kernels.convolution(buf80, arg189_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf82, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg189_1
            assert_size_stride_grouped((arg184_1, arg185_1, arg186_1, arg187_1, arg188_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = empty_strided_cuda((1, 256, 7, 7), (12544, 49, 7, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_100, x_101], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf81, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, buf83, 256, 49, stream=raw_stream0)
            del arg184_1
            del arg185_1
            del arg186_1
            del arg187_1
            del arg188_1
            assert_size_stride_grouped((arg190_1, arg191_1, arg192_1, arg193_1, arg194_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf84 = reinterpret_tensor(buf81, (1, 256, 7, 7), (12544, 49, 7, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [x_102, x_103], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf82, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, buf84, 256, 49, stream=raw_stream0)
            del arg190_1
            del arg191_1
            del arg192_1
            del arg193_1
            del arg194_1
            del buf82
            buf85 = empty_strided_cuda((8, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_100, x_101, reshape, q, matmul, x_102, x_103, reshape_1, k], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf83, (8, 49, 32), (1568, 1, 49), 0), reinterpret_tensor(buf84, (8, 32, 49), (1568, 49, 1), 0), out=buf85)
            del buf83
            assert_size_stride(arg207_1, (8, 49, 49), (2401, 49, 1), 'input')
            buf86 = empty_strided_cuda((1, 8, 49, 49), (19208, 1, 392, 8), torch.float32)
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1], Original ATen: [aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_view_18.run(buf85, arg207_1, buf86, 8, 2401, stream=raw_stream0)
            del arg207_1
            del buf85
            assert_size_stride(arg208_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution]
            buf87 = extern_kernels.convolution(buf86, arg208_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf87, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg208_1
            del buf86
            assert_size_stride(arg209_1, (8, ), (1, ), 'input')
            buf88 = empty_strided_cuda((1, 8, 49, 1), (392, 1, 8, 392), torch.float32)
            buf89 = empty_strided_cuda((1, 8, 49, 1), (392, 1, 8, 392), torch.float32)
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19.run(buf87, arg209_1, buf88, buf89, 392, 49, stream=raw_stream0)
            buf90 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_20.run(buf90, arg209_1, buf88, buf89, 19208, stream=raw_stream0)
            del arg209_1
            assert_size_stride(arg210_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3, attn_4], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            buf91 = extern_kernels.convolution(buf90, arg210_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf91, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg210_1
            assert_size_stride(arg195_1, (1024, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_104], Original ATen: [aten.convolution]
            buf92 = extern_kernels.convolution(buf80, arg195_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf92, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg195_1
            del buf80
            assert_size_stride_grouped((arg196_1, arg197_1, arg198_1, arg199_1, arg200_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf93 = empty_strided_cuda((1, 1024, 7, 7), (50176, 49, 7, 1), torch.float32)
            buf96 = empty_strided_cuda((1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [x_104, x_105, x_106], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_21.run(buf92, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, buf93, buf96, 1024, 49, stream=raw_stream0)
            del arg196_1
            del arg197_1
            del arg198_1
            del arg199_1
            del arg200_1
            assert_size_stride(arg211_1, (8, ), (1, ), 'input')
            buf94 = reinterpret_tensor(buf90, (1, 8, 49, 49), (19208, 2401, 49, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3, attn_4], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_22.run(buf91, arg211_1, buf94, 8, 2401, stream=raw_stream0)
            del arg211_1
            buf95 = reinterpret_tensor(buf92, (8, 49, 128), (6272, 128, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [matmul, attn, attn_1, attn_2, attn_3, attn_4, matmul_1, reshape_2, v], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf94, (8, 49, 49), (2401, 49, 1), 0), reinterpret_tensor(buf93, (8, 49, 128), (6272, 1, 49), 0), out=buf95)
            del buf93
            assert_size_stride(arg201_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_106], Original ATen: [aten.convolution]
            buf97 = extern_kernels.convolution(buf96, arg201_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf97, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg201_1
            del buf96
            assert_size_stride_grouped((arg202_1, arg203_1, arg204_1, arg205_1, arg206_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf98 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, x_108, reshape_3, x_106, x_107, x_109], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23.run(buf98, buf95, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, 50176, stream=raw_stream0)
            del arg202_1
            del arg203_1
            del arg204_1
            del arg205_1
            del arg206_1
            buf99 = empty_strided_cuda((1, 1024, 14, 14), (200704, 1, 14336, 1024), torch.float32)
            buf100 = buf99; del buf99  # reuse
            buf101 = buf100; del buf100  # reuse
            buf102 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [x_110, x_111], Original ATen: [aten.arange, aten._to_copy, aten.add, aten.mul, aten.sub, aten.clamp, aten.view, aten._unsafe_index, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24.run(buf102, buf98, 200704, stream=raw_stream0)
            assert_size_stride(arg212_1, (96, 1024, 1, 1), (1024, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_111, x_112], Original ATen: [aten.gelu, aten.convolution]
            buf103 = extern_kernels.convolution(buf102, arg212_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf103, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg212_1
            assert_size_stride_grouped((arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf104 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [x_111, x_112, x_113, gamma_8, mul_9, x_114], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf104, buf103, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, 18816, stream=raw_stream0)
            del arg213_1
            del arg214_1
            del arg215_1
            del arg216_1
            del arg217_1
            del arg218_1
            del buf103
            assert_size_stride(arg219_1, (384, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_115], Original ATen: [aten.convolution]
            buf105 = extern_kernels.convolution(buf104, arg219_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg219_1
            assert_size_stride_grouped((arg220_1, arg221_1, arg222_1, arg223_1, arg224_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf106 = buf105; del buf105  # reuse
            buf107 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_115, x_116, x_117], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf107, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, 75264, stream=raw_stream0)
            del arg220_1
            del arg221_1
            del arg222_1
            del arg223_1
            del arg224_1
            assert_size_stride(arg225_1, (384, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_117, x_118], Original ATen: [aten.gelu, aten.convolution]
            buf108 = extern_kernels.convolution(buf107, arg225_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf108, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg225_1
            del buf107
            assert_size_stride_grouped((arg226_1, arg227_1, arg228_1, arg229_1, arg230_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf109 = buf108; del buf108  # reuse
            buf110 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [x_117, x_118, x_119, x_120], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf110, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, 75264, stream=raw_stream0)
            del arg226_1
            del arg227_1
            del arg228_1
            del arg229_1
            del arg230_1
            assert_size_stride(arg231_1, (96, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_120, x_122], Original ATen: [aten.gelu, aten.convolution]
            buf111 = extern_kernels.convolution(buf110, arg231_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf111, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg231_1
            del buf110
            assert_size_stride_grouped((arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf112 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [x_120, x_122, x_123, gamma_9, mul_10, x_125], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf112, buf111, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, 18816, stream=raw_stream0)
            del arg232_1
            del arg233_1
            del arg234_1
            del arg235_1
            del arg236_1
            del arg237_1
            del buf111
            assert_size_stride(arg238_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_126], Original ATen: [aten.convolution]
            buf113 = extern_kernels.convolution(buf112, arg238_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf113, (1, 96, 7, 7), (4704, 1, 672, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg238_1
            assert_size_stride_grouped((arg239_1, arg240_1, arg241_1, arg242_1, arg243_1), ((96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf114 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [x_126, x_127], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_16.run(buf114, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, 4704, stream=raw_stream0)
            del arg239_1
            del arg240_1
            del arg241_1
            del arg242_1
            del arg243_1
            assert_size_stride(arg244_1, (256, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_128], Original ATen: [aten.convolution]
            buf115 = extern_kernels.convolution(buf114, arg244_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf115, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg244_1
            assert_size_stride(arg250_1, (256, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_130], Original ATen: [aten.convolution]
            buf116 = extern_kernels.convolution(buf114, arg250_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf116, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg250_1
            assert_size_stride_grouped((arg245_1, arg246_1, arg247_1, arg248_1, arg249_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf117 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [x_128, x_129], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf115, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, buf117, 256, 49, stream=raw_stream0)
            del arg245_1
            del arg246_1
            del arg247_1
            del arg248_1
            del arg249_1
            assert_size_stride_grouped((arg251_1, arg252_1, arg253_1, arg254_1, arg255_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf118 = reinterpret_tensor(buf115, (1, 256, 7, 7), (12544, 49, 7, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [x_130, x_131], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf116, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, buf118, 256, 49, stream=raw_stream0)
            del arg251_1
            del arg252_1
            del arg253_1
            del arg254_1
            del arg255_1
            del buf116
            buf119 = reinterpret_tensor(buf94, (8, 49, 49), (2401, 49, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [x_128, x_129, reshape_4, q_1, matmul_2, x_130, x_131, reshape_5, k_1], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf117, (8, 49, 32), (1568, 1, 49), 0), reinterpret_tensor(buf118, (8, 32, 49), (1568, 49, 1), 0), out=buf119)
            del buf117
            assert_size_stride(arg268_1, (8, 49, 49), (2401, 49, 1), 'input')
            buf120 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6], Original ATen: [aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_view_18.run(buf119, arg268_1, buf120, 8, 2401, stream=raw_stream0)
            del arg268_1
            del buf119
            assert_size_stride(arg269_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution]
            buf121 = extern_kernels.convolution(buf120, arg269_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf121, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg269_1
            del buf120
            assert_size_stride(arg270_1, (8, ), (1, ), 'input')
            buf122 = buf89; del buf89  # reuse
            buf123 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19.run(buf121, arg270_1, buf122, buf123, 392, 49, stream=raw_stream0)
            buf124 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7, attn_8], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_20.run(buf124, arg270_1, buf122, buf123, 19208, stream=raw_stream0)
            del arg270_1
            assert_size_stride(arg271_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7, attn_8, attn_9], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            buf125 = extern_kernels.convolution(buf124, arg271_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf125, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg271_1
            assert_size_stride(arg256_1, (1024, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_132], Original ATen: [aten.convolution]
            buf126 = extern_kernels.convolution(buf114, arg256_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf126, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg256_1
            del buf114
            assert_size_stride_grouped((arg257_1, arg258_1, arg259_1, arg260_1, arg261_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf127 = reinterpret_tensor(buf98, (1, 1024, 7, 7), (50176, 49, 7, 1), 0); del buf98  # reuse
            buf130 = reinterpret_tensor(buf95, (1, 1024, 7, 7), (50176, 1, 7168, 1024), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [x_132, x_133, x_134], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_21.run(buf126, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, buf127, buf130, 1024, 49, stream=raw_stream0)
            del arg257_1
            del arg258_1
            del arg259_1
            del arg260_1
            del arg261_1
            assert_size_stride(arg272_1, (8, ), (1, ), 'input')
            buf128 = reinterpret_tensor(buf124, (1, 8, 49, 49), (19208, 2401, 49, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7, attn_8, attn_9], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_22.run(buf125, arg272_1, buf128, 8, 2401, stream=raw_stream0)
            del arg272_1
            buf129 = reinterpret_tensor(buf126, (8, 49, 128), (6272, 128, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_5, attn_6, attn_7, attn_8, attn_9, matmul_3, reshape_6, v_1], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf128, (8, 49, 49), (2401, 49, 1), 0), reinterpret_tensor(buf127, (8, 49, 128), (6272, 1, 49), 0), out=buf129)
            del buf127
            assert_size_stride(arg262_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_134], Original ATen: [aten.convolution]
            buf131 = extern_kernels.convolution(buf130, arg262_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf131, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg262_1
            del buf130
            assert_size_stride_grouped((arg263_1, arg264_1, arg265_1, arg266_1, arg267_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [matmul_3, x_136, reshape_7, x_134, x_135, x_137], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_transpose_view_23.run(buf132, buf129, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, 50176, stream=raw_stream0)
            del arg263_1
            del arg264_1
            del arg265_1
            del arg266_1
            del arg267_1
            buf133 = buf102; del buf102  # reuse
            buf134 = buf133; del buf133  # reuse
            buf135 = buf134; del buf134  # reuse
            buf136 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten.arange, aten._to_copy, aten.add, aten.mul, aten.sub, aten.clamp, aten.view, aten._unsafe_index, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_index_add_arange_clamp_gelu_mul_sub_view_24.run(buf136, buf132, 200704, stream=raw_stream0)
            assert_size_stride(arg273_1, (96, 1024, 1, 1), (1024, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_139, x_140], Original ATen: [aten.gelu, aten.convolution]
            buf137 = extern_kernels.convolution(buf136, arg273_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf137, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg273_1
            del buf136
            assert_size_stride_grouped((arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf138 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [x_139, x_140, x_141, gamma_10, mul_12, x_142], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf138, buf137, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, 18816, stream=raw_stream0)
            del arg274_1
            del arg275_1
            del arg276_1
            del arg277_1
            del arg278_1
            del arg279_1
            del buf137
            assert_size_stride(arg280_1, (384, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_143], Original ATen: [aten.convolution]
            buf139 = extern_kernels.convolution(buf138, arg280_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf139, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg280_1
            assert_size_stride_grouped((arg281_1, arg282_1, arg283_1, arg284_1, arg285_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf140 = buf139; del buf139  # reuse
            buf141 = buf140; del buf140  # reuse
            # Topologically Sorted Source Nodes: [x_143, x_144, x_145], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf141, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, 75264, stream=raw_stream0)
            del arg281_1
            del arg282_1
            del arg283_1
            del arg284_1
            del arg285_1
            assert_size_stride(arg286_1, (384, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_145, x_146], Original ATen: [aten.gelu, aten.convolution]
            buf142 = extern_kernels.convolution(buf141, arg286_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf142, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg286_1
            del buf141
            assert_size_stride_grouped((arg287_1, arg288_1, arg289_1, arg290_1, arg291_1), ((384, ), (384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf143 = buf142; del buf142  # reuse
            buf144 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [x_145, x_146, x_147, x_148], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_13.run(buf144, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, 75264, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg290_1
            del arg291_1
            assert_size_stride(arg292_1, (96, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_148, x_150], Original ATen: [aten.gelu, aten.convolution]
            buf145 = extern_kernels.convolution(buf144, arg292_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf145, (1, 96, 14, 14), (18816, 1, 1344, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg292_1
            del buf144
            assert_size_stride_grouped((arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1), ((96, ), (96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf146 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [x_148, x_150, x_151, gamma_11, mul_13, x_153], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_14.run(buf146, buf145, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, 18816, stream=raw_stream0)
            del arg293_1
            del arg294_1
            del arg295_1
            del arg296_1
            del arg297_1
            del arg298_1
            del buf145
            assert_size_stride(arg305_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [local_q], Original ATen: [aten.convolution]
            buf147 = extern_kernels.convolution(buf146, arg305_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf147, (1, 96, 7, 7), (4704, 1, 672, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg305_1
            assert_size_stride(arg306_1, (96, ), (1, ), 'input')
            buf148 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [local_q, pool_q, q_2], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_avg_pool2d_convolution_25.run(buf148, arg306_1, buf146, 4704, stream=raw_stream0)
            del arg306_1
            assert_size_stride(arg307_1, (128, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [local_q, pool_q, q_2, x_156], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add]
            buf149 = extern_kernels.convolution(buf148, arg307_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf149, (1, 128, 7, 7), (6272, 1, 896, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg307_1
            del buf148
            assert_size_stride(arg313_1, (128, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_158], Original ATen: [aten.convolution]
            buf150 = extern_kernels.convolution(buf146, arg313_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf150, (1, 128, 14, 14), (25088, 1, 1792, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg313_1
            assert_size_stride_grouped((arg308_1, arg309_1, arg310_1, arg311_1, arg312_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf151 = empty_strided_cuda((1, 128, 7, 7), (6272, 49, 7, 1), torch.float32)
            # Topologically Sorted Source Nodes: [local_q, pool_q, q_2, x_156, x_157], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_avg_pool2d_convolution_26.run(buf149, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, buf151, 128, 49, stream=raw_stream0)
            del arg308_1
            del arg309_1
            del arg310_1
            del arg311_1
            del arg312_1
            del buf149
            assert_size_stride_grouped((arg314_1, arg315_1, arg316_1, arg317_1, arg318_1), ((128, ), (128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf152 = empty_strided_cuda((1, 128, 14, 14), (25088, 196, 14, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_158, x_159], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_27.run(buf150, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, buf152, 128, 196, stream=raw_stream0)
            del arg314_1
            del arg315_1
            del arg316_1
            del arg317_1
            del arg318_1
            del buf150
            buf153 = empty_strided_cuda((8, 49, 196), (9604, 196, 1), torch.float32)
            # Topologically Sorted Source Nodes: [local_q, pool_q, q_2, x_156, x_157, reshape_8, q_3, matmul_4, x_158, x_159, reshape_9, k_2], Original ATen: [aten.convolution, aten.avg_pool2d, aten.add, aten._native_batch_norm_legit_no_training, aten.view, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf151, (8, 49, 16), (784, 1, 49), 0), reinterpret_tensor(buf152, (8, 16, 196), (3136, 196, 1), 0), out=buf153)
            del buf151
            assert_size_stride(arg331_1, (8, 49, 196), (9604, 196, 1), 'input')
            buf158 = reinterpret_tensor(buf153, (1, 8, 49, 196), (76832, 9604, 196, 1), 0); del buf153  # reuse
            # Topologically Sorted Source Nodes: [matmul_4, attn_10, attn_11, attn_12], Original ATen: [aten.view, aten.mul, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_mul_prepare_softmax_online_view_28.run(buf158, arg331_1, 392, 196, stream=raw_stream0)
            del arg331_1
            assert_size_stride(arg319_1, (512, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_160], Original ATen: [aten.convolution]
            buf156 = extern_kernels.convolution(buf146, arg319_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf156, (1, 512, 14, 14), (100352, 1, 7168, 512), torch.float32, 'torch.ops.aten.convolution.default')
            del arg319_1
            assert_size_stride_grouped((arg320_1, arg321_1, arg322_1, arg323_1, arg324_1), ((512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf157 = reinterpret_tensor(buf24, (1, 512, 14, 14), (100352, 196, 14, 1), 0); del buf24  # reuse
            buf160 = reinterpret_tensor(buf23, (1, 512, 14, 14), (100352, 1, 7168, 512), 0); del buf23  # reuse
            # Topologically Sorted Source Nodes: [x_160, x_161, x_162], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_29.run(buf156, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, buf157, buf160, 512, 196, stream=raw_stream0)
            del arg320_1
            del arg321_1
            del arg322_1
            del arg323_1
            del arg324_1
            del buf156
            buf159 = reinterpret_tensor(buf152, (8, 49, 64), (3136, 64, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [matmul_4, attn_10, attn_11, attn_12, matmul_5, reshape_10, v_2], Original ATen: [aten.view, aten.mul, aten.add, aten._softmax, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf158, (8, 49, 196), (9604, 196, 1), 0), reinterpret_tensor(buf157, (8, 196, 64), (12544, 1, 196), 0), out=buf159)
            del buf157
            del buf158
            assert_size_stride(arg325_1, (512, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_162], Original ATen: [aten.convolution]
            buf161 = extern_kernels.convolution(buf160, arg325_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=512, bias=None)
            assert_tensor_metadata(buf161, (1, 512, 7, 7), (25088, 1, 3584, 512), torch.float32, 'torch.ops.aten.convolution.default')
            del arg325_1
            del buf160
            assert_size_stride_grouped((arg326_1, arg327_1, arg328_1, arg329_1, arg330_1), ((512, ), (512, ), (512, ), (512, ), (512, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf162 = buf161; del buf161  # reuse
            buf163 = buf162; del buf162  # reuse
            # Topologically Sorted Source Nodes: [matmul_5, x_164, reshape_11, x_162, x_163, x_165, x_166], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_30.run(buf163, buf159, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, 25088, stream=raw_stream0)
            del arg326_1
            del arg327_1
            del arg328_1
            del arg329_1
            del arg330_1
            del buf159
            assert_size_stride(arg332_1, (176, 512, 1, 1), (512, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_166, x_167], Original ATen: [aten.gelu, aten.convolution]
            buf164 = extern_kernels.convolution(buf163, arg332_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf164, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg332_1
            del buf163
            assert_size_stride(arg299_1, (176, 96, 3, 3), (864, 9, 3, 1), 'input')
            buf165 = empty_strided_cuda((176, 96, 3, 3), (864, 1, 288, 96), torch.float32)
            # Topologically Sorted Source Nodes: [x_154], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_31.run(arg299_1, buf165, 16896, 9, stream=raw_stream0)
            del arg299_1
            # Topologically Sorted Source Nodes: [x_154], Original ATen: [aten.convolution]
            buf166 = extern_kernels.convolution(buf146, buf165, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf166, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del buf146
            del buf165
            assert_size_stride_grouped((arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf167 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [x_166, x_167, x_168, x_154, x_155, x_169], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_32.run(buf167, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, buf166, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, 8624, stream=raw_stream0)
            del arg300_1
            del arg301_1
            del arg302_1
            del arg303_1
            del arg304_1
            del arg333_1
            del arg334_1
            del arg335_1
            del arg336_1
            del arg337_1
            del buf166
            assert_size_stride(arg338_1, (704, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_170], Original ATen: [aten.convolution]
            buf168 = extern_kernels.convolution(buf167, arg338_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf168, (1, 704, 7, 7), (34496, 1, 4928, 704), torch.float32, 'torch.ops.aten.convolution.default')
            del arg338_1
            assert_size_stride_grouped((arg339_1, arg340_1, arg341_1, arg342_1, arg343_1), ((704, ), (704, ), (704, ), (704, ), (704, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf169 = buf168; del buf168  # reuse
            buf170 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [x_170, x_171, x_172], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33.run(buf170, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, 34496, stream=raw_stream0)
            del arg339_1
            del arg340_1
            del arg341_1
            del arg342_1
            del arg343_1
            assert_size_stride(arg344_1, (704, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_172, x_173], Original ATen: [aten.gelu, aten.convolution]
            buf171 = extern_kernels.convolution(buf170, arg344_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=704, bias=None)
            assert_tensor_metadata(buf171, (1, 704, 7, 7), (34496, 1, 4928, 704), torch.float32, 'torch.ops.aten.convolution.default')
            del arg344_1
            del buf170
            assert_size_stride_grouped((arg345_1, arg346_1, arg347_1, arg348_1, arg349_1), ((704, ), (704, ), (704, ), (704, ), (704, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf172 = buf171; del buf171  # reuse
            buf173 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [x_172, x_173, x_174, x_175], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33.run(buf173, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, 34496, stream=raw_stream0)
            del arg345_1
            del arg346_1
            del arg347_1
            del arg348_1
            del arg349_1
            assert_size_stride(arg350_1, (176, 704, 1, 1), (704, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_175, x_177], Original ATen: [aten.gelu, aten.convolution]
            buf174 = extern_kernels.convolution(buf173, arg350_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf174, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg350_1
            del buf173
            assert_size_stride_grouped((arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf175 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [x_175, x_177, x_178, gamma_12, mul_15, x_180], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34.run(buf175, buf174, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, 8624, stream=raw_stream0)
            del arg351_1
            del arg352_1
            del arg353_1
            del arg354_1
            del arg355_1
            del arg356_1
            del buf174
            assert_size_stride(arg357_1, (528, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_181], Original ATen: [aten.convolution]
            buf176 = extern_kernels.convolution(buf175, arg357_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf176, (1, 528, 7, 7), (25872, 1, 3696, 528), torch.float32, 'torch.ops.aten.convolution.default')
            del arg357_1
            assert_size_stride_grouped((arg358_1, arg359_1, arg360_1, arg361_1, arg362_1), ((528, ), (528, ), (528, ), (528, ), (528, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf177 = buf176; del buf176  # reuse
            buf178 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [x_181, x_182, x_183], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35.run(buf178, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, 25872, stream=raw_stream0)
            del arg358_1
            del arg359_1
            del arg360_1
            del arg361_1
            del arg362_1
            assert_size_stride(arg363_1, (528, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_183, x_184], Original ATen: [aten.gelu, aten.convolution]
            buf179 = extern_kernels.convolution(buf178, arg363_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=528, bias=None)
            assert_tensor_metadata(buf179, (1, 528, 7, 7), (25872, 1, 3696, 528), torch.float32, 'torch.ops.aten.convolution.default')
            del arg363_1
            del buf178
            assert_size_stride_grouped((arg364_1, arg365_1, arg366_1, arg367_1, arg368_1), ((528, ), (528, ), (528, ), (528, ), (528, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf180 = buf179; del buf179  # reuse
            buf181 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [x_183, x_184, x_185, x_186], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35.run(buf181, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, 25872, stream=raw_stream0)
            del arg364_1
            del arg365_1
            del arg366_1
            del arg367_1
            del arg368_1
            assert_size_stride(arg369_1, (176, 528, 1, 1), (528, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_186, x_188], Original ATen: [aten.gelu, aten.convolution]
            buf182 = extern_kernels.convolution(buf181, arg369_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf182, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg369_1
            del buf181
            assert_size_stride_grouped((arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf183 = buf175; del buf175  # reuse
            # Topologically Sorted Source Nodes: [x_186, x_188, x_189, gamma_13, mul_16, x_191], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34.run(buf183, buf182, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, 8624, stream=raw_stream0)
            del arg370_1
            del arg371_1
            del arg372_1
            del arg373_1
            del arg374_1
            del arg375_1
            del buf182
            assert_size_stride(arg376_1, (256, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_192], Original ATen: [aten.convolution]
            buf184 = extern_kernels.convolution(buf183, arg376_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf184, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg376_1
            assert_size_stride(arg382_1, (256, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_194], Original ATen: [aten.convolution]
            buf185 = extern_kernels.convolution(buf183, arg382_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf185, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg382_1
            assert_size_stride_grouped((arg377_1, arg378_1, arg379_1, arg380_1, arg381_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf186 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [x_192, x_193], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf184, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, buf186, 256, 49, stream=raw_stream0)
            del arg377_1
            del arg378_1
            del arg379_1
            del arg380_1
            del arg381_1
            assert_size_stride_grouped((arg383_1, arg384_1, arg385_1, arg386_1, arg387_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf187 = reinterpret_tensor(buf184, (1, 256, 7, 7), (12544, 49, 7, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [x_194, x_195], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf185, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, buf187, 256, 49, stream=raw_stream0)
            del arg383_1
            del arg384_1
            del arg385_1
            del arg386_1
            del arg387_1
            del buf185
            buf188 = reinterpret_tensor(buf128, (8, 49, 49), (2401, 49, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [x_192, x_193, reshape_12, q_4, matmul_6, x_194, x_195, reshape_13, k_3], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf186, (8, 49, 32), (1568, 1, 49), 0), reinterpret_tensor(buf187, (8, 32, 49), (1568, 49, 1), 0), out=buf188)
            del buf186
            assert_size_stride(arg400_1, (8, 49, 49), (2401, 49, 1), 'input')
            buf189 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14], Original ATen: [aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_view_18.run(buf188, arg400_1, buf189, 8, 2401, stream=raw_stream0)
            del arg400_1
            del buf188
            assert_size_stride(arg401_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution]
            buf190 = extern_kernels.convolution(buf189, arg401_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf190, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg401_1
            del buf189
            assert_size_stride(arg402_1, (8, ), (1, ), 'input')
            buf191 = buf123; del buf123  # reuse
            buf192 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19.run(buf190, arg402_1, buf191, buf192, 392, 49, stream=raw_stream0)
            buf193 = buf190; del buf190  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15, attn_16], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_20.run(buf193, arg402_1, buf191, buf192, 19208, stream=raw_stream0)
            del arg402_1
            assert_size_stride(arg403_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15, attn_16, attn_17], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            buf194 = extern_kernels.convolution(buf193, arg403_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf194, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg403_1
            assert_size_stride(arg388_1, (1024, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_196], Original ATen: [aten.convolution]
            buf195 = extern_kernels.convolution(buf183, arg388_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf195, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg388_1
            assert_size_stride_grouped((arg389_1, arg390_1, arg391_1, arg392_1, arg393_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf196 = reinterpret_tensor(buf132, (1, 1024, 7, 7), (50176, 49, 7, 1), 0); del buf132  # reuse
            buf199 = reinterpret_tensor(buf129, (1, 1024, 7, 7), (50176, 1, 7168, 1024), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [x_196, x_197, x_198], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_21.run(buf195, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, buf196, buf199, 1024, 49, stream=raw_stream0)
            del arg389_1
            del arg390_1
            del arg391_1
            del arg392_1
            del arg393_1
            assert_size_stride(arg404_1, (8, ), (1, ), 'input')
            buf197 = reinterpret_tensor(buf193, (1, 8, 49, 49), (19208, 2401, 49, 1), 0); del buf193  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15, attn_16, attn_17], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_22.run(buf194, arg404_1, buf197, 8, 2401, stream=raw_stream0)
            del arg404_1
            buf198 = reinterpret_tensor(buf195, (8, 49, 128), (6272, 128, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [matmul_6, attn_13, attn_14, attn_15, attn_16, attn_17, matmul_7, reshape_14, v_3], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf197, (8, 49, 49), (2401, 49, 1), 0), reinterpret_tensor(buf196, (8, 49, 128), (6272, 1, 49), 0), out=buf198)
            del buf196
            assert_size_stride(arg394_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_198], Original ATen: [aten.convolution]
            buf200 = extern_kernels.convolution(buf199, arg394_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf200, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg394_1
            del buf199
            assert_size_stride_grouped((arg395_1, arg396_1, arg397_1, arg398_1, arg399_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf201 = buf200; del buf200  # reuse
            buf202 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [matmul_7, x_200, reshape_15, x_198, x_199, x_201, x_202], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36.run(buf202, buf198, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, 50176, stream=raw_stream0)
            del arg395_1
            del arg396_1
            del arg397_1
            del arg398_1
            del arg399_1
            assert_size_stride(arg405_1, (176, 1024, 1, 1), (1024, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_202, x_203], Original ATen: [aten.gelu, aten.convolution]
            buf203 = extern_kernels.convolution(buf202, arg405_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf203, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg405_1
            assert_size_stride_grouped((arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf204 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [x_202, x_203, x_204, gamma_14, mul_18, x_205], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34.run(buf204, buf203, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, 8624, stream=raw_stream0)
            del arg406_1
            del arg407_1
            del arg408_1
            del arg409_1
            del arg410_1
            del arg411_1
            del buf203
            assert_size_stride(arg412_1, (528, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_206], Original ATen: [aten.convolution]
            buf205 = extern_kernels.convolution(buf204, arg412_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf205, (1, 528, 7, 7), (25872, 1, 3696, 528), torch.float32, 'torch.ops.aten.convolution.default')
            del arg412_1
            assert_size_stride_grouped((arg413_1, arg414_1, arg415_1, arg416_1, arg417_1), ((528, ), (528, ), (528, ), (528, ), (528, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf206 = buf205; del buf205  # reuse
            buf207 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [x_206, x_207, x_208], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35.run(buf207, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, 25872, stream=raw_stream0)
            del arg413_1
            del arg414_1
            del arg415_1
            del arg416_1
            del arg417_1
            assert_size_stride(arg418_1, (528, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_208, x_209], Original ATen: [aten.gelu, aten.convolution]
            buf208 = extern_kernels.convolution(buf207, arg418_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=528, bias=None)
            assert_tensor_metadata(buf208, (1, 528, 7, 7), (25872, 1, 3696, 528), torch.float32, 'torch.ops.aten.convolution.default')
            del arg418_1
            del buf207
            assert_size_stride_grouped((arg419_1, arg420_1, arg421_1, arg422_1, arg423_1), ((528, ), (528, ), (528, ), (528, ), (528, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf209 = buf208; del buf208  # reuse
            buf210 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [x_208, x_209, x_210, x_211], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_35.run(buf210, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, 25872, stream=raw_stream0)
            del arg419_1
            del arg420_1
            del arg421_1
            del arg422_1
            del arg423_1
            assert_size_stride(arg424_1, (176, 528, 1, 1), (528, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_211, x_213], Original ATen: [aten.gelu, aten.convolution]
            buf211 = extern_kernels.convolution(buf210, arg424_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf211, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg424_1
            del buf210
            assert_size_stride_grouped((arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf212 = buf204; del buf204  # reuse
            # Topologically Sorted Source Nodes: [x_211, x_213, x_214, gamma_15, mul_19, x_216], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34.run(buf212, buf211, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, 8624, stream=raw_stream0)
            del arg425_1
            del arg426_1
            del arg427_1
            del arg428_1
            del arg429_1
            del arg430_1
            del buf211
            assert_size_stride(arg431_1, (256, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_217], Original ATen: [aten.convolution]
            buf213 = extern_kernels.convolution(buf212, arg431_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf213, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg431_1
            assert_size_stride(arg437_1, (256, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_219], Original ATen: [aten.convolution]
            buf214 = extern_kernels.convolution(buf212, arg437_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf214, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg437_1
            assert_size_stride_grouped((arg432_1, arg433_1, arg434_1, arg435_1, arg436_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf215 = buf187; del buf187  # reuse
            # Topologically Sorted Source Nodes: [x_217, x_218], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf213, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, buf215, 256, 49, stream=raw_stream0)
            del arg432_1
            del arg433_1
            del arg434_1
            del arg435_1
            del arg436_1
            assert_size_stride_grouped((arg438_1, arg439_1, arg440_1, arg441_1, arg442_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf216 = reinterpret_tensor(buf213, (1, 256, 7, 7), (12544, 49, 7, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [x_219, x_220], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_17.run(buf214, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, buf216, 256, 49, stream=raw_stream0)
            del arg438_1
            del arg439_1
            del arg440_1
            del arg441_1
            del arg442_1
            del buf214
            buf217 = reinterpret_tensor(buf197, (8, 49, 49), (2401, 49, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [x_217, x_218, reshape_16, q_5, matmul_8, x_219, x_220, reshape_17, k_4], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf215, (8, 49, 32), (1568, 1, 49), 0), reinterpret_tensor(buf216, (8, 32, 49), (1568, 49, 1), 0), out=buf217)
            del buf215
            del buf216
            assert_size_stride(arg455_1, (8, 49, 49), (2401, 49, 1), 'input')
            buf218 = buf194; del buf194  # reuse
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19], Original ATen: [aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_view_18.run(buf217, arg455_1, buf218, 8, 2401, stream=raw_stream0)
            del arg455_1
            del buf217
            assert_size_stride(arg456_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution]
            buf219 = extern_kernels.convolution(buf218, arg456_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf219, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg456_1
            del buf218
            assert_size_stride(arg457_1, (8, ), (1, ), 'input')
            buf220 = buf192; del buf192  # reuse
            buf221 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_mul_prepare_softmax_online_view_19.run(buf219, arg457_1, buf220, buf221, 392, 49, stream=raw_stream0)
            buf222 = buf219; del buf219  # reuse
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20, attn_21], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_20.run(buf222, arg457_1, buf220, buf221, 19208, stream=raw_stream0)
            del arg457_1
            del buf220
            del buf221
            assert_size_stride(arg458_1, (8, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20, attn_21, attn_22], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            buf223 = extern_kernels.convolution(buf222, arg458_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf223, (1, 8, 49, 49), (19208, 1, 392, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg458_1
            assert_size_stride(arg443_1, (1024, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_221], Original ATen: [aten.convolution]
            buf224 = extern_kernels.convolution(buf212, arg443_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf224, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg443_1
            assert_size_stride_grouped((arg444_1, arg445_1, arg446_1, arg447_1, arg448_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf225 = reinterpret_tensor(buf202, (1, 1024, 7, 7), (50176, 49, 7, 1), 0); del buf202  # reuse
            buf228 = reinterpret_tensor(buf198, (1, 1024, 7, 7), (50176, 1, 7168, 1024), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [x_221, x_222, x_223], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_21.run(buf224, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, buf225, buf228, 1024, 49, stream=raw_stream0)
            del arg444_1
            del arg445_1
            del arg446_1
            del arg447_1
            del arg448_1
            assert_size_stride(arg459_1, (8, ), (1, ), 'input')
            buf226 = reinterpret_tensor(buf222, (1, 8, 49, 49), (19208, 2401, 49, 1), 0); del buf222  # reuse
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20, attn_21, attn_22], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__softmax_add_convolution_mul_view_22.run(buf223, arg459_1, buf226, 8, 2401, stream=raw_stream0)
            del arg459_1
            del buf223
            buf227 = reinterpret_tensor(buf224, (8, 49, 128), (6272, 128, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [matmul_8, attn_18, attn_19, attn_20, attn_21, attn_22, matmul_9, reshape_18, v_4], Original ATen: [aten.view, aten.mul, aten.add, aten.convolution, aten._softmax, aten.permute, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf226, (8, 49, 49), (2401, 49, 1), 0), reinterpret_tensor(buf225, (8, 49, 128), (6272, 1, 49), 0), out=buf227)
            del buf225
            del buf226
            assert_size_stride(arg449_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_223], Original ATen: [aten.convolution]
            buf229 = extern_kernels.convolution(buf228, arg449_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf229, (1, 1024, 7, 7), (50176, 1, 7168, 1024), torch.float32, 'torch.ops.aten.convolution.default')
            del arg449_1
            del buf228
            assert_size_stride_grouped((arg450_1, arg451_1, arg452_1, arg453_1, arg454_1), ((1024, ), (1024, ), (1024, ), (1024, ), (1024, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf230 = buf229; del buf229  # reuse
            buf231 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [matmul_9, x_225, reshape_19, x_223, x_224, x_226, x_227], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution, aten._native_batch_norm_legit_no_training, aten.add, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training__unsafe_view_add_clone_convolution_gelu_transpose_view_36.run(buf231, buf227, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, 50176, stream=raw_stream0)
            del arg450_1
            del arg451_1
            del arg452_1
            del arg453_1
            del arg454_1
            del buf227
            assert_size_stride(arg460_1, (176, 1024, 1, 1), (1024, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_227, x_228], Original ATen: [aten.gelu, aten.convolution]
            buf232 = extern_kernels.convolution(buf231, arg460_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf232, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg460_1
            del buf231
            assert_size_stride_grouped((arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf233 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [x_227, x_228, x_229, gamma_16, mul_21, x_230], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mul_view_34.run(buf233, buf232, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, 8624, stream=raw_stream0)
            del arg461_1
            del arg462_1
            del arg463_1
            del arg464_1
            del arg465_1
            del arg466_1
            del buf232
            assert_size_stride(arg467_1, (704, 176, 1, 1), (176, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_231], Original ATen: [aten.convolution]
            buf234 = extern_kernels.convolution(buf233, arg467_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf234, (1, 704, 7, 7), (34496, 1, 4928, 704), torch.float32, 'torch.ops.aten.convolution.default')
            del arg467_1
            assert_size_stride_grouped((arg468_1, arg469_1, arg470_1, arg471_1, arg472_1), ((704, ), (704, ), (704, ), (704, ), (704, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf235 = buf234; del buf234  # reuse
            buf236 = buf235; del buf235  # reuse
            # Topologically Sorted Source Nodes: [x_231, x_232, x_233], Original ATen: [aten.convolution, aten._native_batch_norm_legit_no_training, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33.run(buf236, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, 34496, stream=raw_stream0)
            del arg468_1
            del arg469_1
            del arg470_1
            del arg471_1
            del arg472_1
            assert_size_stride(arg473_1, (704, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_233, x_234], Original ATen: [aten.gelu, aten.convolution]
            buf237 = extern_kernels.convolution(buf236, arg473_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=704, bias=None)
            assert_tensor_metadata(buf237, (1, 704, 7, 7), (34496, 1, 4928, 704), torch.float32, 'torch.ops.aten.convolution.default')
            del arg473_1
            del buf236
            assert_size_stride_grouped((arg474_1, arg475_1, arg476_1, arg477_1, arg478_1), ((704, ), (704, ), (704, ), (704, ), (704, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf238 = buf237; del buf237  # reuse
            buf239 = buf238; del buf238  # reuse
            # Topologically Sorted Source Nodes: [x_233, x_234, x_235, x_236], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_gelu_33.run(buf239, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, 34496, stream=raw_stream0)
            del arg474_1
            del arg475_1
            del arg476_1
            del arg477_1
            del arg478_1
            assert_size_stride(arg479_1, (176, 704, 1, 1), (704, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_236, x_238], Original ATen: [aten.gelu, aten.convolution]
            buf240 = extern_kernels.convolution(buf239, arg479_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf240, (1, 176, 7, 7), (8624, 1, 1232, 176), torch.float32, 'torch.ops.aten.convolution.default')
            del arg479_1
            del buf239
            assert_size_stride_grouped((arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1), ((176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, ), (176, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf241 = buf233; del buf233  # reuse
            buf242 = empty_strided_cuda((1, 176), (176, 1), torch.float32)
            buf243 = buf242; del buf242  # reuse
            # Topologically Sorted Source Nodes: [x_236, x_238, x_239, gamma_17, mul_22, x_241, x_242, x_243], Original ATen: [aten.gelu, aten.convolution, aten._native_batch_norm_legit_no_training, aten.view, aten.mul, aten.add, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_convolution_gelu_mean_mul_view_37.run(buf241, buf243, buf240, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, 176, 49, stream=raw_stream0)
            del arg480_1
            del arg481_1
            del arg482_1
            del arg483_1
            del arg484_1
            del arg485_1
            del arg486_1
            del arg487_1
            del arg488_1
            del arg489_1
            del buf240
            del buf241
            assert_size_stride(arg490_1, (1000, 176), (176, 1), 'input')
            buf244 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_245], Original ATen: [aten.t, aten.addmm]
            extern_kernels.mm(buf243, reinterpret_tensor(arg490_1, (176, 1000), (1, 176), 0), out=buf244)
            del arg490_1
            assert_size_stride(arg492_1, (1000, 176), (176, 1), 'input')
            buf245 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_dist], Original ATen: [aten.t, aten.addmm]
            extern_kernels.mm(buf243, reinterpret_tensor(arg492_1, (176, 1000), (1, 176), 0), out=buf245)
            del arg492_1
            del buf243
            assert_size_stride_grouped((arg491_1, arg493_1), ((1000, ), (1000, )), ((1, ), (1, )), 'input')
            buf246 = buf244; del buf244  # reuse
            # Topologically Sorted Source Nodes: [x_245, x_dist, add_30, x_246], Original ATen: [aten.addmm, aten.add, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_addmm_div_38.run(buf246, arg491_1, arg493_1, buf245, 1000, stream=raw_stream0)
            del arg491_1
            del arg493_1
            del buf245
        return (buf246, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((16, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((32, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((128, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((32, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((128, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((32, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((48, 32, 3, 3), (288, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((192, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((192, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((48, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((192, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((192, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((48, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((96, 48, 3, 3), (432, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((384, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((384, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((96, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((288, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((288, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((96, 288, 1, 1), (288, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((288, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((288, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((96, 288, 1, 1), (288, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((288, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((288, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((96, 288, 1, 1), (288, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((256, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((256, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((1024, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((8, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((96, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((384, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((384, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((96, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((256, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((256, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((1024, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((8, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((96, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((384, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((384, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((96, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((176, 96, 3, 3), (864, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((128, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((128, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((512, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((512, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((8, 49, 196), (9604, 196, 1), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((176, 512, 1, 1), (512, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((704, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((704, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((176, 704, 1, 1), (704, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((528, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((528, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((176, 528, 1, 1), (528, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((256, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((256, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((1024, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((8, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((176, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((528, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((528, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((528, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((176, 528, 1, 1), (528, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((256, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((256, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((1024, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((8, 49, 49), (2401, 49, 1), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((8, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((176, 1024, 1, 1), (1024, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((704, 176, 1, 1), (176, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((704, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg477_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg478_1 = rand_strided((704, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg479_1 = rand_strided((176, 704, 1, 1), (704, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg480_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg481_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg482_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg483_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg484_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg485_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg486_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg487_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg488_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg489_1 = rand_strided((176, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg490_1 = rand_strided((1000, 176), (176, 1), device='cuda:0', dtype=torch.float32)
    arg491_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg492_1 = rand_strided((1000, 176), (176, 1), device='cuda:0', dtype=torch.float32)
    arg493_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

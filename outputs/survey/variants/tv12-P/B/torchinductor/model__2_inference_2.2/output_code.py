# AOT ID: ['2_inference']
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


# kernel path: /workspace/work/survey/cache/xk/cxklwwtozhkggz6mi6xorkjxtq3cj57yzg7uspk5a23mpuzkkcjn.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg1_1 : Tensor "f32[1, 3, 240, 240][172800, 57600, 240, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 518400, 'x': 691200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3
    xnumel = 57600
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 57600*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/om/comh6nx5sdep7emqpx6vaqrmyjejl6jaxpo6cezcsu64e5ec65wz.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[32, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/dd/cddzsbxxqn2uh67sagllto2pphqczmawbr4ogzf3puh774px3a6u.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_3 => add_2, div, exp, neg
# Graph fragment:
#   %convolution : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_1 : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=add_1]
#   %unsqueeze : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %neg : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_1,), kwargs = {})
#   %exp : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_2 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, %add_2), kwargs = {})
#   return %add_1,%div
triton_poi_fused__native_batch_norm_legit_no_training_silu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5530112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e2/ce2mfxzs6n3ddeaqaffm3szoftretcugl2nclz4dtboxdo6gyec5.py
# Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_5 => add_3, add_4, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_4 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   return %add_4
triton_poi_fused__native_batch_norm_legit_no_training_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5530112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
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


# kernel path: /workspace/work/survey/cache/dh/cdhinotthwyqmepexdwkvrf6jsca6botn7eeounibcbd2l53ndqa.py
# Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
# Graph fragment:
#   %add_4 : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=add_4]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   return %buf7
triton_red_fused_mean_silu_4 = async_compile.triton('triton_red_fused_mean_silu_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1872128, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_4(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3616
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 32
    x0 = (xindex % 32)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 128*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 14400, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 32*(((r0_2 + 128*x1) % 14400))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wm/cwm2w7x57je6yc6yn6oaa2rg7ecqwtyqy32vfqyg5tplkvgpulvd.py
# Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
# Graph fragment:
#   %buf7 : Tensor "f32[1, 32, 1, 1, 113][3616, 1, 3616, 3616, 32]cuda:0" = PlaceHolder[target=buf7]
#   %buf8 : Tensor "f32[1, 32, 1, 1][32, 1, 32, 32]cuda:0" = PlaceHolder[target=buf8]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   return %buf8,%mean
triton_red_fused_mean_silu_5 = async_compile.triton('triton_red_fused_mean_silu_5', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 14720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_5(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 32
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 32*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp4 = tl.full([1, 1], 14400.0, tl.float32)
    tmp5 = (tmp2 / tmp4)
    tl.store(in_out_ptr0 + (x0), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gk/cgkc6idjyhh5aqntq7f4n33ugh2flbg6h4xp77w43jffyqhsvi4k.py
# Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
#   scale_1 => convolution_2
#   scale_2 => add_6, div_2, exp_2, neg_2
# Graph fragment:
#   %buf10 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=buf10]
#   %arg12_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_2,), kwargs = {})
#   %exp_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_6 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_2, 1), kwargs = {})
#   %div_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_2, %add_6), kwargs = {})
#   return %div_2
triton_poi_fused_convolution_mean_silu_6 = async_compile.triton('triton_poi_fused_convolution_mean_silu_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hf/chft7wxqv27okzhwcdkfzbbnmkjnjrdxzrpvuyzm57xd5ccjy2nc.py
# Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3, scale_4, input_7], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   input_7 => mul_4
#   scale => mean
#   scale_1 => convolution_2
#   scale_2 => add_6, div_2, exp_2, neg_2
#   scale_3 => convolution_3
#   scale_4 => sigmoid
# Graph fragment:
#   %buf12 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=buf12]
#   %arg14_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %add_4 : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=add_4]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_2,), kwargs = {})
#   %exp_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_6 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_2, 1), kwargs = {})
#   %div_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_2, %add_6), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_2, %arg13_1, %arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_3,), kwargs = {})
#   %mul_4 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid, %div_1), kwargs = {})
#   return %mul_4
triton_poi_fused_convolution_mean_mul_sigmoid_silu_7 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5529856}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_7(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 460800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z7/cz74vcuqw76qvr7nj4542ediv7tuirkqgexijdeiejhpesu43pnh.py
# Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_9 => add_7, add_8, mul_5, mul_6, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg16_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %unsqueeze_16 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg16_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_17), kwargs = {})
#   %add_7 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg17_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_8 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %unsqueeze_23), kwargs = {})
#   return %add_8
triton_poi_fused__native_batch_norm_legit_no_training_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2765056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 230400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 16)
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


# kernel path: /workspace/work/survey/cache/4p/c4paba5jy5eluciewwgjbwpe2cfnogzidsgzuh74i7nqbjwq5rck.py
# Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_12 => add_11, div_3, exp_3, neg_3
#   scale_5 => mean_1
# Graph fragment:
#   %add_10 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_10]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_10,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_11 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %add_11), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   return %buf18
triton_red_fused_mean_silu_9 = async_compile.triton('triton_red_fused_mean_silu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 936064, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_9(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1808
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 16
    x0 = (xindex % 16)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 128*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 14400, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 16*(((r0_2 + 128*x1) % 14400))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oo/coofh3mu6tefvzxwqoayj2jnbgszwv2c2q4bkkonc3xogervu37x.py
# Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_12 => add_11, div_3, exp_3, neg_3
#   scale_5 => mean_1
# Graph fragment:
#   %buf18 : Tensor "f32[1, 16, 1, 1, 113][1808, 1, 1808, 1808, 16]cuda:0" = PlaceHolder[target=buf18]
#   %buf19 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf19]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_10,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_11 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %add_11), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   return %buf19,%mean_1
triton_red_fused_mean_silu_10 = async_compile.triton('triton_red_fused_mean_silu_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 7360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_10(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 16
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 16*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp4 = tl.full([1, 1], 14400.0, tl.float32)
    tmp5 = (tmp2 / tmp4)
    tl.store(in_out_ptr0 + (x0), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/db/cdbydxjcv4jlmeb6iz2cnel7jfwon3c7woyfbzj25zsdxddx64hj.py
# Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_12 => add_11, div_3, exp_3, neg_3
#   scale_5 => mean_1
#   scale_6 => convolution_6
#   scale_7 => add_12, div_4, exp_4, neg_4
# Graph fragment:
#   %buf21 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0" = PlaceHolder[target=buf21]
#   %arg26_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_10,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_11 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %add_11), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg25_1, %arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_6,), kwargs = {})
#   %exp_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_12 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_6, %add_12), kwargs = {})
#   return %div_4
triton_poi_fused_convolution_mean_silu_11 = async_compile.triton('triton_poi_fused_convolution_mean_silu_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_11(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tj/ctj2ao2ihcctmd35xoi4mmd6r77r4q7yj4pj5bcfz4x6l6f5nqpd.py
# Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7, scale_8, scale_9, input_13], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_12 => add_11, div_3, exp_3, neg_3
#   input_13 => mul_9
#   scale_5 => mean_1
#   scale_6 => convolution_6
#   scale_7 => add_12, div_4, exp_4, neg_4
#   scale_8 => convolution_7
#   scale_9 => sigmoid_1
# Graph fragment:
#   %buf23 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0" = PlaceHolder[target=buf23]
#   %arg28_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %add_10 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_10]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_10,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_11 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %add_11), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg25_1, %arg26_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_6,), kwargs = {})
#   %exp_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_12 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_6, %add_12), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_4, %arg27_1, %arg28_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_7,), kwargs = {})
#   %mul_9 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_1, %div_3), kwargs = {})
#   return %mul_9
triton_poi_fused_convolution_mean_mul_sigmoid_silu_12 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2764928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_12(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 230400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 16)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vj/cvj5aglkimgtgvxgisxn7cuanx4x2akjwwdqaspdjfbegippm3hy.py
# Topologically Sorted Source Nodes: [input_15, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_15 => add_13, add_14, mul_10, mul_11, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   result => add_15
# Graph fragment:
#   %convolution_8 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg30_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %arg31_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %arg32_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_8 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_8]
#   %unsqueeze_32 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_33), kwargs = {})
#   %add_13 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg33_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_39), kwargs = {})
#   %add_15 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_14, %add_8), kwargs = {})
#   return %add_15
triton_poi_fused__native_batch_norm_legit_no_training_add_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3686656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 230400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 16)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gx/cgxxios2tieq5kcrfn6k4nlnr7jpkwob2momc2yv5dqpszr5tl3c.py
# Topologically Sorted Source Nodes: [input_17, input_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_17 => add_16, add_17, mul_12, mul_13, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   input_18 => add_18, div_5, exp_5, neg_5
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 96, 120, 120][1382400, 1, 11520, 96]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg35_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %arg36_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %add_17 : Tensor "f32[1, 96, 120, 120][1382400, 1, 11520, 96]cuda:0" = PlaceHolder[target=add_17]
#   %unsqueeze_40 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_41), kwargs = {})
#   %add_16 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg36_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_17 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_47), kwargs = {})
#   %neg_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_17,), kwargs = {})
#   %exp_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_18 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_17, %add_18), kwargs = {})
#   return %add_17,%div_5
triton_poi_fused__native_batch_norm_legit_no_training_silu_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16590336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1382400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jk/cjkt4pqpez2trbxaead2c2pisffxlhnmiufxlnlhpplwo6wqvdvh.py
# Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_20 => add_19, add_20, mul_14, mul_15, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
# Graph fragment:
#   %convolution_10 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=convolution_10]
#   %arg40_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %arg41_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %unsqueeze_48 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_49), kwargs = {})
#   %add_19 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg41_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_20 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_55), kwargs = {})
#   return %add_20
triton_poi_fused__native_batch_norm_legit_no_training_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4148736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 345600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 96)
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


# kernel path: /workspace/work/survey/cache/4j/c4juovtfixs36uhvbkidtfcfve4rwuvwthyqzbbnhof5ertvg3jg.py
# Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_21 => add_21, div_6, exp_6, neg_6
#   scale_10 => mean_2
# Graph fragment:
#   %add_20 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=add_20]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_20,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_21 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_20, %add_21), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   return %buf32
triton_red_fused_mean_silu_16 = async_compile.triton('triton_red_fused_mean_silu_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1404672, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_16(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 2784
    r0_numel = 125
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 96
    x0 = (xindex % 96)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 125*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 3600, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 96*(((r0_2 + 125*x1) % 3600))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6s/c6skjtxooymzhkrd2goifb5sfrx33s23qlzb6y2lh6pn6ts5rvqj.py
# Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_21 => add_21, div_6, exp_6, neg_6
#   scale_10 => mean_2
# Graph fragment:
#   %buf32 : Tensor "f32[1, 96, 1, 1, 29][2784, 1, 2784, 2784, 96]cuda:0" = PlaceHolder[target=buf32]
#   %buf33 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]cuda:0" = PlaceHolder[target=buf33]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_20,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_21 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_20, %add_21), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   return %buf33,%mean_2
triton_per_fused_mean_silu_17 = async_compile.triton('triton_per_fused_mean_silu_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 11904, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_17(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 96
    r0_numel = 29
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
    tmp0 = tl.load(in_ptr0 + (x0 + 96*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 3600.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/an/canaff7wjwyzoacrjwwj7ajd5qvj5kcw3fe4clavtkxujqzlykux.py
# Topologically Sorted Source Nodes: [input_21, scale_10, scale_11, scale_12, scale_13, scale_14, input_22], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_21 => add_21, div_6, exp_6, neg_6
#   input_22 => mul_16
#   scale_10 => mean_2
#   scale_11 => convolution_11
#   scale_12 => add_22, div_7, exp_7, neg_7
#   scale_13 => convolution_12
#   scale_14 => sigmoid_2
# Graph fragment:
#   %buf37 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0" = PlaceHolder[target=buf37]
#   %arg47_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %add_20 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=add_20]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_20,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_21 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_20, %add_21), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   %convolution_11 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_2, %arg44_1, %arg45_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_11,), kwargs = {})
#   %exp_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_22 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_11, %add_22), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_7, %arg46_1, %arg47_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_12,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_2, %div_6), kwargs = {})
#   return %mul_16
triton_poi_fused_convolution_mean_mul_sigmoid_silu_18 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4147968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_18(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 345600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 96)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4l/c4lv4jqkuz6lvlvld3rla7ljnk6vpia53pgtzjntbbaxplajbnue.py
# Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_24 => add_23, add_24, mul_17, mul_18, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
# Graph fragment:
#   %convolution_13 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=convolution_13]
#   %arg49_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %unsqueeze_56 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_57), kwargs = {})
#   %add_23 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg50_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg51_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_17, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_24 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_18, %unsqueeze_63), kwargs = {})
#   return %add_24
triton_poi_fused__native_batch_norm_legit_no_training_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1037184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 86400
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


# kernel path: /workspace/work/survey/cache/ak/cakyhaauliqefmywfxflek7k4zpsmwmowhdafc4tvnvpabnuuohv.py
# Topologically Sorted Source Nodes: [input_26, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_26 => add_25, add_26, mul_19, mul_20, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_27 => add_27, div_8, exp_8, neg_8
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=convolution_14]
#   %arg54_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %arg56_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %arg57_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %add_26 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_26]
#   %unsqueeze_64 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg54_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_65), kwargs = {})
#   %add_25 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg55_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg56_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_19, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_26 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_20, %unsqueeze_71), kwargs = {})
#   %neg_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_26,), kwargs = {})
#   %exp_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_8,), kwargs = {})
#   %add_27 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_8, 1), kwargs = {})
#   %div_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_26, %add_27), kwargs = {})
#   return %add_26,%div_8
triton_poi_fused__native_batch_norm_legit_no_training_silu_20 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6223104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 518400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 144)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/f7/cf7dezn2p5c6rggzfrpiwd2c36se7vjmqeqjzuc3rlufhv24ptns.py
# Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_29 => add_28, add_29, mul_21, mul_22, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg59_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %arg61_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg61_1]
#   %arg62_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %unsqueeze_72 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_73), kwargs = {})
#   %add_28 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg60_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_21 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg61_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_21, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_29 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %unsqueeze_79), kwargs = {})
#   return %add_29
triton_poi_fused__native_batch_norm_legit_no_training_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_21', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6223104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_21(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 518400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 144)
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


# kernel path: /workspace/work/survey/cache/gn/cgnyu5zkehhfgbmhhu5auwlozjf6tnxxliuxmjc4n4ja7x4k3oan.py
# Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_30 => add_30, div_9, exp_9, neg_9
#   scale_15 => mean_3
# Graph fragment:
#   %add_29 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_29]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_29,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_30 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_29, %add_30), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   return %buf46
triton_red_fused_mean_silu_22 = async_compile.triton('triton_red_fused_mean_silu_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 8192, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2107008, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_22(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 4176
    r0_numel = 125
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 144
    x0 = (xindex % 144)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 125*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 3600, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 144*(((r0_2 + 125*x1) % 3600))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l7/cl7mo544vdsc6v5ljx4t5rja5e6w4rvpl7ljkz3v4pnpspsscjp6.py
# Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_30 => add_30, div_9, exp_9, neg_9
#   scale_15 => mean_3
# Graph fragment:
#   %buf46 : Tensor "f32[1, 144, 1, 1, 29][4176, 1, 4176, 4176, 144]cuda:0" = PlaceHolder[target=buf46]
#   %buf47 : Tensor "f32[1, 144, 1, 1][144, 1, 144, 144]cuda:0" = PlaceHolder[target=buf47]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_29,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_30 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_29, %add_30), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   return %buf47,%mean_3
triton_per_fused_mean_silu_23 = async_compile.triton('triton_per_fused_mean_silu_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 17856, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_23(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 144
    r0_numel = 29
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
    tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 3600.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hx/chxpslmrnauubo6pzxdnfodr2whcfjaekylrc6cbrbst2i2z444t.py
# Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_30 => add_30, div_9, exp_9, neg_9
#   scale_15 => mean_3
#   scale_16 => convolution_16
#   scale_17 => add_31, div_10, exp_10, neg_10
# Graph fragment:
#   %buf49 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0" = PlaceHolder[target=buf49]
#   %arg64_1 : Tensor "f32[6][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_29,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_30 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_29, %add_30), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_3, %arg63_1, %arg64_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_16,), kwargs = {})
#   %exp_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_31 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_16, %add_31), kwargs = {})
#   return %div_10
triton_poi_fused_convolution_mean_silu_24 = async_compile.triton('triton_poi_fused_convolution_mean_silu_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 72}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_24(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 6
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/a3/ca3n2aykjwrlpufqqrrgzibv2lrn7qlm7fbbupci2lnjeg6nxzks.py
# Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17, scale_18, scale_19, input_31], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_30 => add_30, div_9, exp_9, neg_9
#   input_31 => mul_23
#   scale_15 => mean_3
#   scale_16 => convolution_16
#   scale_17 => add_31, div_10, exp_10, neg_10
#   scale_18 => convolution_17
#   scale_19 => sigmoid_3
# Graph fragment:
#   %buf51 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=buf51]
#   %arg66_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %add_29 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_29]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_29,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_30 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_29, %add_30), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_3, %arg63_1, %arg64_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_16,), kwargs = {})
#   %exp_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_31 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_16, %add_31), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_10, %arg65_1, %arg66_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_17,), kwargs = {})
#   %mul_23 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_3, %div_9), kwargs = {})
#   return %mul_23
triton_poi_fused_convolution_mean_mul_sigmoid_silu_25 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6221952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_25(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 518400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 144)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d2/cd2gs6utoyop6gbasqb7gdo6ksm5ubu6b2qsnxxszp3t3kjytntb.py
# Topologically Sorted Source Nodes: [input_33, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_33 => add_32, add_33, mul_24, mul_25, rsqrt_10, sub_10, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
#   result_1 => add_34
# Graph fragment:
#   %convolution_18 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=convolution_18]
#   %arg68_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %arg69_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %add_24 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=add_24]
#   %unsqueeze_80 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg68_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %sub_10 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_81), kwargs = {})
#   %add_32 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg69_1, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_32,), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_10, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %unsqueeze_83), kwargs = {})
#   %unsqueeze_84 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg70_1, -1), kwargs = {})
#   %unsqueeze_85 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_84, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_85), kwargs = {})
#   %unsqueeze_86 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_87 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_86, -1), kwargs = {})
#   %add_33 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_87), kwargs = {})
#   %add_34 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_33, %add_24), kwargs = {})
#   return %add_34
triton_poi_fused__native_batch_norm_legit_no_training_add_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1382784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 86400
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
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gs/cgswcambnuowvkilrt4mxyta4biirz24wtlh3drscytrxdg2tl6r.py
# Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_47 => add_48, add_49, mul_35, mul_36, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
# Graph fragment:
#   %convolution_25 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg97_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %unsqueeze_120 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_121), kwargs = {})
#   %add_48 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_35 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg99_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_49 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %unsqueeze_127), kwargs = {})
#   return %add_49
triton_poi_fused__native_batch_norm_legit_no_training_27 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_27', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1557504}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 129600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 144)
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


# kernel path: /workspace/work/survey/cache/lt/cltr36wriao6sa3voowihhd6tfltzubgooc6wkzeslvxb7apyrc2.py
# Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_48 => add_50, div_15, exp_15, neg_15
#   scale_25 => mean_5
# Graph fragment:
#   %add_49 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=add_49]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_49,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_50 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_49, %add_50), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   return %buf74
triton_red_fused_mean_silu_28 = async_compile.triton('triton_red_fused_mean_silu_28', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 527616, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_28(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1152
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 144
    x0 = (xindex % 144)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 113*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 900, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 144*(((r0_2 + 113*x1) % 900))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m4/cm4tsoyztstwrxpxqpuhwfet7uxfexm44sax6vcivee3hvdc4fdr.py
# Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_48 => add_50, div_15, exp_15, neg_15
#   scale_25 => mean_5
# Graph fragment:
#   %buf74 : Tensor "f32[1, 144, 1, 1, 8][1152, 1, 1152, 1152, 144]cuda:0" = PlaceHolder[target=buf74]
#   %buf75 : Tensor "f32[1, 144, 1, 1][144, 1, 144, 144]cuda:0" = PlaceHolder[target=buf75]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_49,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_50 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_49, %add_50), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   return %buf75,%mean_5
triton_per_fused_mean_silu_29 = async_compile.triton('triton_per_fused_mean_silu_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5760, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_29(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 144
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
    tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 900.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/q7/cq7jguwusay4ovqrhudhr5oxyzl47krv7xwzobpn3ixclbw7gdrs.py
# Topologically Sorted Source Nodes: [input_48, scale_25, scale_26, scale_27, scale_28, scale_29, input_49], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_48 => add_50, div_15, exp_15, neg_15
#   input_49 => mul_37
#   scale_25 => mean_5
#   scale_26 => convolution_26
#   scale_27 => add_51, div_16, exp_16, neg_16
#   scale_28 => convolution_27
#   scale_29 => sigmoid_5
# Graph fragment:
#   %buf79 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=buf79]
#   %arg104_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %add_49 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=add_49]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_49,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_50 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_49, %add_50), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   %convolution_26 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_5, %arg101_1, %arg102_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_16 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_26,), kwargs = {})
#   %exp_16 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_51 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_26, %add_51), kwargs = {})
#   %convolution_27 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_16, %arg103_1, %arg104_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_27,), kwargs = {})
#   %mul_37 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_5, %div_15), kwargs = {})
#   return %mul_37
triton_poi_fused_convolution_mean_mul_sigmoid_silu_30 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_30', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1556352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_30(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 129600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 144)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c6/cc6m67twsvuyjsjcsp4nesg337efaromikpqr4jht7batuzy6bk5.py
# Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_51 => add_52, add_53, mul_38, mul_39, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=convolution_28]
#   %arg106_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %arg107_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg107_1]
#   %arg108_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %arg109_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %unsqueeze_128 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_129), kwargs = {})
#   %add_52 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg107_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_38 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg108_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_39 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg109_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_53 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_135), kwargs = {})
#   return %add_53
triton_poi_fused__native_batch_norm_legit_no_training_31 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_31', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 432640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_31(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 40)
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


# kernel path: /workspace/work/survey/cache/rm/crmusqzwxeqiadudym5aan5zneg5dvwacwvvsxvuvfwxrs6gcxz3.py
# Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_53 => add_54, add_55, mul_40, mul_41, rsqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   input_54 => add_56, div_17, exp_17, neg_17
# Graph fragment:
#   %convolution_29 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=convolution_29]
#   %arg111_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg111_1]
#   %arg112_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %add_55 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_55]
#   %unsqueeze_136 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg111_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_137), kwargs = {})
#   %add_54 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg112_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_40 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg113_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_55 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_143), kwargs = {})
#   %neg_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_55,), kwargs = {})
#   %exp_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_17,), kwargs = {})
#   %add_56 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_17, 1), kwargs = {})
#   %div_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_55, %add_56), kwargs = {})
#   return %add_55,%div_17
triton_poi_fused__native_batch_norm_legit_no_training_silu_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2595840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 216000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w4/cw4qqvy7sqiu6z2ouo4mo4ukzzu5lllax5hs4mhicocn77ti32m4.py
# Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_56 => add_57, add_58, mul_42, mul_43, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
# Graph fragment:
#   %convolution_30 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=convolution_30]
#   %arg116_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %arg119_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %unsqueeze_144 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg116_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %unsqueeze_145), kwargs = {})
#   %add_57 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg117_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_43 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg119_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_58 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %unsqueeze_151), kwargs = {})
#   return %add_58
triton_poi_fused__native_batch_norm_legit_no_training_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2595840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 216000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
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


# kernel path: /workspace/work/survey/cache/mj/cmjojer3x52jtdxhfgxlnmv6flmsho3ktrdtrbbldnlj2s5gtu7g.py
# Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_57 => add_59, div_18, exp_18, neg_18
#   scale_30 => mean_6
# Graph fragment:
#   %add_58 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_58]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_58,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_59 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_58, %add_59), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   return %buf88
triton_red_fused_mean_silu_34 = async_compile.triton('triton_red_fused_mean_silu_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 879360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_34(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 240
    x0 = (xindex % 240)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 113*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 900, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 240*(((r0_2 + 113*x1) % 900))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ml/cmlxb5wna4hucc4sqqhomnpzu5tuke6uifojhc4qio7vcp7br73b.py
# Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_57 => add_59, div_18, exp_18, neg_18
#   scale_30 => mean_6
# Graph fragment:
#   %buf88 : Tensor "f32[1, 240, 1, 1, 8][1920, 1, 1920, 1920, 240]cuda:0" = PlaceHolder[target=buf88]
#   %buf89 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf89]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_58,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_59 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_58, %add_59), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   return %buf89,%mean_6
triton_per_fused_mean_silu_35 = async_compile.triton('triton_per_fused_mean_silu_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 9600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_35(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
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
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 900.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fe/cfeqxzbcnjhj54rf35usmr475b2vq3qffc4zxdm3ggmgqtdwlq4s.py
# Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_57 => add_59, div_18, exp_18, neg_18
#   scale_30 => mean_6
#   scale_31 => convolution_31
#   scale_32 => add_60, div_19, exp_19, neg_19
# Graph fragment:
#   %buf91 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0" = PlaceHolder[target=buf91]
#   %arg121_1 : Tensor "f32[10][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_58,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_59 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_58, %add_59), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_6, %arg120_1, %arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_31,), kwargs = {})
#   %exp_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_60 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_31, %add_60), kwargs = {})
#   return %div_19
triton_poi_fused_convolution_mean_silu_36 = async_compile.triton('triton_poi_fused_convolution_mean_silu_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_36(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/co/ccondzwyoqoebb6w245z3op52knwgefmxg7nhoma6bvf4wtbqqyw.py
# Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32, scale_33, scale_34, input_58], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_57 => add_59, div_18, exp_18, neg_18
#   input_58 => mul_44
#   scale_30 => mean_6
#   scale_31 => convolution_31
#   scale_32 => add_60, div_19, exp_19, neg_19
#   scale_33 => convolution_32
#   scale_34 => sigmoid_6
# Graph fragment:
#   %buf93 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=buf93]
#   %arg123_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %add_58 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_58]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_58,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_59 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_58, %add_59), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_6, %arg120_1, %arg121_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_31,), kwargs = {})
#   %exp_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_60 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_31, %add_60), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_19, %arg122_1, %arg123_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_32,), kwargs = {})
#   %mul_44 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_6, %div_18), kwargs = {})
#   return %mul_44
triton_poi_fused_convolution_mean_mul_sigmoid_silu_37 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2593920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_37(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 216000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 240)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kl/cklhzxwdkwqbsbqndu4gzmvpkvwxweyplzo772mue2kzbumk3o6y.py
# Topologically Sorted Source Nodes: [input_60, result_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_60 => add_61, add_62, mul_45, mul_46, rsqrt_19, sub_19, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   result_3 => add_63
# Graph fragment:
#   %convolution_33 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=convolution_33]
#   %arg125_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %arg126_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %arg127_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %arg128_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %add_53 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=add_53]
#   %unsqueeze_152 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_19 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %unsqueeze_153), kwargs = {})
#   %add_61 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg126_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_61,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg127_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_45, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg128_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_62 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_46, %unsqueeze_159), kwargs = {})
#   %add_63 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_62, %add_53), kwargs = {})
#   return %add_63
triton_poi_fused__native_batch_norm_legit_no_training_add_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 576640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 36000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 40)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j5/cj5wkfh7ptapxjzthepwyimyunv4c45v2a2jrk5thn62b6gw4od7.py
# Topologically Sorted Source Nodes: [input_74], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_74 => add_77, add_78, mul_56, mul_57, rsqrt_24, sub_24, unsqueeze_192, unsqueeze_193, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199
# Graph fragment:
#   %convolution_40 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=convolution_40]
#   %arg154_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg154_1]
#   %arg155_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %arg156_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %arg157_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %unsqueeze_192 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg154_1, -1), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, -1), kwargs = {})
#   %sub_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_193), kwargs = {})
#   %add_77 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg155_1, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_77,), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_24, -1), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, -1), kwargs = {})
#   %mul_56 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %unsqueeze_195), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg156_1, -1), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_196, -1), kwargs = {})
#   %mul_57 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_56, %unsqueeze_197), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg157_1, -1), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, -1), kwargs = {})
#   %add_78 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %unsqueeze_199), kwargs = {})
#   return %add_78
triton_poi_fused__native_batch_norm_legit_no_training_39 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_39', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 651840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 54000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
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


# kernel path: /workspace/work/survey/cache/se/csewu322ceh33a7t4bd6iypg3spmghqlicd3b5hoadh2v6mh6w3l.py
# Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_75 => add_79, div_24, exp_24, neg_24
#   scale_40 => mean_8
# Graph fragment:
#   %add_78 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=add_78]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_78,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_79 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_78, %add_79), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   return %buf116
triton_red_fused_mean_silu_40 = async_compile.triton('triton_red_fused_mean_silu_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 219840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_40(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 480
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 240
    x0 = (xindex % 240)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 113*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 225, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 240*(((r0_2 + 113*x1) % 225))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uz/cuzvyob2v7zkcnvaifep25tjyvboubvusuknkc572nvfhmmp3fjx.py
# Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_75 => add_79, div_24, exp_24, neg_24
#   scale_40 => mean_8
# Graph fragment:
#   %buf116 : Tensor "f32[1, 240, 1, 1, 2][480, 1, 480, 480, 240]cuda:0" = PlaceHolder[target=buf116]
#   %buf117 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf117]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_78,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_79 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_78, %add_79), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   return %buf117,%mean_8
triton_per_fused_mean_silu_41 = async_compile.triton('triton_per_fused_mean_silu_41', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_41(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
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
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 225.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x3/cx3rsvlqvbwcfqar43l37nqzsjpz3hzshnjysdztyv7jyrugtue2.py
# Topologically Sorted Source Nodes: [input_75, scale_40, scale_41, scale_42, scale_43, scale_44, input_76], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_75 => add_79, div_24, exp_24, neg_24
#   input_76 => mul_58
#   scale_40 => mean_8
#   scale_41 => convolution_41
#   scale_42 => add_80, div_25, exp_25, neg_25
#   scale_43 => convolution_42
#   scale_44 => sigmoid_8
# Graph fragment:
#   %buf121 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=buf121]
#   %arg161_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %add_78 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=add_78]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_78,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_79 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_78, %add_79), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   %convolution_41 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_8, %arg158_1, %arg159_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_25 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_41,), kwargs = {})
#   %exp_25 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_25,), kwargs = {})
#   %add_80 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_25, 1), kwargs = {})
#   %div_25 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_41, %add_80), kwargs = {})
#   %convolution_42 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_25, %arg160_1, %arg161_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_42,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_8, %div_24), kwargs = {})
#   return %mul_58
triton_poi_fused_convolution_mean_mul_sigmoid_silu_42 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 649920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_42(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 54000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 240)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ie/cielkq3izbfajt236e4aqtrqqilrn5jzzczag47mgkvzhthmolkf.py
# Topologically Sorted Source Nodes: [input_78], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_78 => add_81, add_82, mul_59, mul_60, rsqrt_25, sub_25, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
# Graph fragment:
#   %convolution_43 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=convolution_43]
#   %arg163_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg163_1]
#   %arg164_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg164_1]
#   %arg165_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg165_1]
#   %arg166_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg166_1]
#   %unsqueeze_200 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg163_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_43, %unsqueeze_201), kwargs = {})
#   %add_81 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg164_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_81,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_59 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg165_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_59, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg166_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_82 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_60, %unsqueeze_207), kwargs = {})
#   return %add_82
triton_poi_fused__native_batch_norm_legit_no_training_43 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_43', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 217280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_43(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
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


# kernel path: /workspace/work/survey/cache/mq/cmqsllz24jm7imab4iup54an2rqiudlmmzigokelryfe3ikhu6iq.py
# Topologically Sorted Source Nodes: [input_80, input_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_80 => add_83, add_84, mul_61, mul_62, rsqrt_26, sub_26, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215
#   input_81 => add_85, div_26, exp_26, neg_26
# Graph fragment:
#   %convolution_44 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=convolution_44]
#   %arg168_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg168_1]
#   %arg169_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %arg170_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg170_1]
#   %arg171_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg171_1]
#   %add_84 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_84]
#   %unsqueeze_208 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg168_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %sub_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_44, %unsqueeze_209), kwargs = {})
#   %add_83 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg169_1, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_83,), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_26, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %unsqueeze_211), kwargs = {})
#   %unsqueeze_212 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg170_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %unsqueeze_213), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg171_1, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %add_84 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %unsqueeze_215), kwargs = {})
#   %neg_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_84,), kwargs = {})
#   %exp_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_26,), kwargs = {})
#   %add_85 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_26, 1), kwargs = {})
#   %div_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_84, %add_85), kwargs = {})
#   return %add_84,%div_26
triton_poi_fused__native_batch_norm_legit_no_training_silu_44 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_44', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1303680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_44(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 108000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 480)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tr/ctrjjfsphpx3tausmcrkrsr6o2uechkct7pp3gs7tavqdzjtrdl4.py
# Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_83 => add_86, add_87, mul_63, mul_64, rsqrt_27, sub_27, unsqueeze_216, unsqueeze_217, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223
# Graph fragment:
#   %convolution_45 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=convolution_45]
#   %arg173_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg173_1]
#   %arg174_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg174_1]
#   %arg175_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %arg176_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg176_1]
#   %unsqueeze_216 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg173_1, -1), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_216, -1), kwargs = {})
#   %sub_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_45, %unsqueeze_217), kwargs = {})
#   %add_86 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg174_1, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_86,), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_27, -1), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_218, -1), kwargs = {})
#   %mul_63 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %unsqueeze_219), kwargs = {})
#   %unsqueeze_220 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg175_1, -1), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_220, -1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_63, %unsqueeze_221), kwargs = {})
#   %unsqueeze_222 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg176_1, -1), kwargs = {})
#   %unsqueeze_223 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_222, -1), kwargs = {})
#   %add_87 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %unsqueeze_223), kwargs = {})
#   return %add_87
triton_poi_fused__native_batch_norm_legit_no_training_45 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1303680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_45(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 108000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 480)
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


# kernel path: /workspace/work/survey/cache/zp/czpz5gm5wegu7hmafnveoy4kv2vhzbpfkdrdtapm5wr6xuwzx5ho.py
# Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_84 => add_88, div_27, exp_27, neg_27
#   scale_45 => mean_9
# Graph fragment:
#   %add_87 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_87]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_87,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_88 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_87, %add_88), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   return %buf130
triton_red_fused_mean_silu_46 = async_compile.triton('triton_red_fused_mean_silu_46', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_46', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 439680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_46(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 960
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 480
    x0 = (xindex % 480)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 113*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 225, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 480*(((r0_2 + 113*x1) % 225))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xq/cxqja75c7htbfcydcmx3k5ciq3oobygxwbrccbj4vnm32asnycvk.py
# Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_84 => add_88, div_27, exp_27, neg_27
#   scale_45 => mean_9
# Graph fragment:
#   %buf130 : Tensor "f32[1, 480, 1, 1, 2][960, 1, 960, 960, 480]cuda:0" = PlaceHolder[target=buf130]
#   %buf131 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=buf131]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_87,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_88 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_87, %add_88), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   return %buf131,%mean_9
triton_per_fused_mean_silu_47 = async_compile.triton('triton_per_fused_mean_silu_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_47', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 7680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_47(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 480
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
    tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 225.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yk/cyk3xcm7fjfkmxe7dzzem3zaphtpgw2e3wzmqg2hrfuvfrrpykxl.py
# Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_84 => add_88, div_27, exp_27, neg_27
#   scale_45 => mean_9
#   scale_46 => convolution_46
#   scale_47 => add_89, div_28, exp_28, neg_28
# Graph fragment:
#   %buf133 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0" = PlaceHolder[target=buf133]
#   %arg178_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_87,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_88 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_87, %add_88), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   %convolution_46 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_9, %arg177_1, %arg178_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_46,), kwargs = {})
#   %exp_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_89 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_46, %add_89), kwargs = {})
#   return %div_28
triton_poi_fused_convolution_mean_silu_48 = async_compile.triton('triton_poi_fused_convolution_mean_silu_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_48(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 20
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5x/c5x4ghaf5yyf5yevoknh5kyrrfv6hbj7riyuq3lzxpmuvun35ict.py
# Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47, scale_48, scale_49, input_85], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_84 => add_88, div_27, exp_27, neg_27
#   input_85 => mul_65
#   scale_45 => mean_9
#   scale_46 => convolution_46
#   scale_47 => add_89, div_28, exp_28, neg_28
#   scale_48 => convolution_47
#   scale_49 => sigmoid_9
# Graph fragment:
#   %buf135 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0" = PlaceHolder[target=buf135]
#   %arg180_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %add_87 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_87]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_87,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_88 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_87, %add_88), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   %convolution_46 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_9, %arg177_1, %arg178_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_46,), kwargs = {})
#   %exp_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_89 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_46, %add_89), kwargs = {})
#   %convolution_47 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_28, %arg179_1, %arg180_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_47,), kwargs = {})
#   %mul_65 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_9, %div_27), kwargs = {})
#   return %mul_65
triton_poi_fused_convolution_mean_mul_sigmoid_silu_49 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_49', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_49', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1299840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_49(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 108000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 480)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fs/cfscmajbqoma7fljz4mamorndizdoa7h6ivysmtu6idiwgitqwmn.py
# Topologically Sorted Source Nodes: [input_87, result_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_87 => add_90, add_91, mul_66, mul_67, rsqrt_28, sub_28, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
#   result_5 => add_92
# Graph fragment:
#   %convolution_48 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=convolution_48]
#   %arg182_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %arg184_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg184_1]
#   %arg185_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %add_82 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=add_82]
#   %unsqueeze_224 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %sub_28 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_225), kwargs = {})
#   %add_90 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg183_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_90,), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %mul_66 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_227), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg184_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_67 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_91 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %unsqueeze_231), kwargs = {})
#   %add_92 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_91, %add_82), kwargs = {})
#   return %add_92
triton_poi_fused__native_batch_norm_legit_no_training_add_50 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_50', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 289280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 18000
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 80)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oj/cojxxxa767v6ryufxvx6xkann5brxhfpodv3yd7olx3roc7gpj5e.py
# Topologically Sorted Source Nodes: [input_114], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_114 => add_120, add_121, mul_87, mul_88, rsqrt_37, sub_37, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303
# Graph fragment:
#   %convolution_63 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=convolution_63]
#   %arg239_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %arg240_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %arg241_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg241_1]
#   %arg242_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %unsqueeze_296 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_63, %unsqueeze_297), kwargs = {})
#   %add_120 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg240_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_120,), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_299), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, -1), kwargs = {})
#   %mul_88 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_87, %unsqueeze_301), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, -1), kwargs = {})
#   %add_121 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_88, %unsqueeze_303), kwargs = {})
#   return %add_121
triton_poi_fused__native_batch_norm_legit_no_training_51 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_51', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 304192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 112)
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


# kernel path: /workspace/work/survey/cache/o6/co6uoebojjubwtg7icezh7ahrzv6s3xut6fjzm7m4yecbqhhprl6.py
# Topologically Sorted Source Nodes: [input_116, input_117], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_116 => add_122, add_123, mul_89, mul_90, rsqrt_38, sub_38, unsqueeze_304, unsqueeze_305, unsqueeze_306, unsqueeze_307, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311
#   input_117 => add_124, div_38, exp_38, neg_38
# Graph fragment:
#   %convolution_64 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=convolution_64]
#   %arg244_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg244_1]
#   %arg245_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg245_1]
#   %arg246_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg246_1]
#   %arg247_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %add_123 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_123]
#   %unsqueeze_304 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_64, %unsqueeze_305), kwargs = {})
#   %add_122 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg245_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_122,), kwargs = {})
#   %unsqueeze_306 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_307 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_306, -1), kwargs = {})
#   %mul_89 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_307), kwargs = {})
#   %unsqueeze_308 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg246_1, -1), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, -1), kwargs = {})
#   %mul_90 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_89, %unsqueeze_309), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg247_1, -1), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, -1), kwargs = {})
#   %add_123 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_90, %unsqueeze_311), kwargs = {})
#   %neg_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_123,), kwargs = {})
#   %exp_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_38,), kwargs = {})
#   %add_124 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_38, 1), kwargs = {})
#   %div_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_123, %add_124), kwargs = {})
#   return %add_123,%div_38
triton_poi_fused__native_batch_norm_legit_no_training_silu_52 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1825152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 151200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 672)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7l/c7lubq675lhd5mlcg37lqkqyzvwj7mr6ddmtl7dojhhrvafbdybt.py
# Topologically Sorted Source Nodes: [input_119], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_119 => add_125, add_126, mul_91, mul_92, rsqrt_39, sub_39, unsqueeze_312, unsqueeze_313, unsqueeze_314, unsqueeze_315, unsqueeze_316, unsqueeze_317, unsqueeze_318, unsqueeze_319
# Graph fragment:
#   %convolution_65 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=convolution_65]
#   %arg249_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg249_1]
#   %arg250_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %arg251_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg251_1]
#   %arg252_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg252_1]
#   %unsqueeze_312 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg249_1, -1), kwargs = {})
#   %unsqueeze_313 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_312, -1), kwargs = {})
#   %sub_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_65, %unsqueeze_313), kwargs = {})
#   %add_125 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg250_1, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_125,), kwargs = {})
#   %unsqueeze_314 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_39, -1), kwargs = {})
#   %unsqueeze_315 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_314, -1), kwargs = {})
#   %mul_91 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_315), kwargs = {})
#   %unsqueeze_316 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg251_1, -1), kwargs = {})
#   %unsqueeze_317 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_316, -1), kwargs = {})
#   %mul_92 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_91, %unsqueeze_317), kwargs = {})
#   %unsqueeze_318 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg252_1, -1), kwargs = {})
#   %unsqueeze_319 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_318, -1), kwargs = {})
#   %add_126 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_92, %unsqueeze_319), kwargs = {})
#   return %add_126
triton_poi_fused__native_batch_norm_legit_no_training_53 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_53', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1825152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_53(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 151200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 672)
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


# kernel path: /workspace/work/survey/cache/kn/cknetzxnywel537jl5nurnmclrguiamahktj5k5kqg7kb5z4rotl.py
# Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_120 => add_127, div_39, exp_39, neg_39
#   scale_65 => mean_13
# Graph fragment:
#   %add_126 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_126]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_126,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_127 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_126, %add_127), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   return %buf186
triton_red_fused_mean_silu_54 = async_compile.triton('triton_red_fused_mean_silu_54', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_54', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 615552, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_54(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1344
    r0_numel = 113
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 672
    x0 = (xindex % 672)
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2 + 113*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 225, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 672*(((r0_2 + 113*x1) % 225))), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
        tmp4 = -tmp3
        tmp5 = libdevice.exp(tmp4)
        tmp6 = tl.full([1, 1], 1.0, tl.float32)
        tmp7 = tmp5 + tmp6
        tmp8 = (tmp3 / tmp7)
        tmp9 = tl.full(tmp8.shape, 0, tmp8.dtype)
        tmp10 = tl.where(tmp2, tmp8, tmp9)
        tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
        tmp13 = _tmp12 + tmp11
        _tmp12 = tl.where(r0_mask & xmask, tmp13, _tmp12)
    tmp12 = tl.sum(_tmp12, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ig/cigzrn7hn2hgocxli5kwubvgqek2wwyermivs6rchhy42w5ndkvk.py
# Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_120 => add_127, div_39, exp_39, neg_39
#   scale_65 => mean_13
# Graph fragment:
#   %buf186 : Tensor "f32[1, 672, 1, 1, 2][1344, 1, 1344, 1344, 672]cuda:0" = PlaceHolder[target=buf186]
#   %buf187 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf187]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_126,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_127 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_126, %add_127), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   return %buf187,%mean_13
triton_per_fused_mean_silu_55 = async_compile.triton('triton_per_fused_mean_silu_55', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_55', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 10752, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_55(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 672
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
    tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 225.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7l/c7lx4skgcrpg7sui6axy4xjx43vbfwgsfeexdstvxclnasspitbu.py
# Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_120 => add_127, div_39, exp_39, neg_39
#   scale_65 => mean_13
#   scale_66 => convolution_66
#   scale_67 => add_128, div_40, exp_40, neg_40
# Graph fragment:
#   %buf189 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0" = PlaceHolder[target=buf189]
#   %arg254_1 : Tensor "f32[28][1]cuda:0" = PlaceHolder[target=arg254_1]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_126,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_127 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_126, %add_127), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   %convolution_66 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_13, %arg253_1, %arg254_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_66,), kwargs = {})
#   %exp_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_40,), kwargs = {})
#   %add_128 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_40, 1), kwargs = {})
#   %div_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_66, %add_128), kwargs = {})
#   return %div_40
triton_poi_fused_convolution_mean_silu_56 = async_compile.triton('triton_poi_fused_convolution_mean_silu_56', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_56', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_56(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 28
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ws/cwskbcg57qwutkebhag5wjof7ve77lb5t6hk77izywhl6ozyrar6.py
# Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67, scale_68, scale_69, input_121], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_120 => add_127, div_39, exp_39, neg_39
#   input_121 => mul_93
#   scale_65 => mean_13
#   scale_66 => convolution_66
#   scale_67 => add_128, div_40, exp_40, neg_40
#   scale_68 => convolution_67
#   scale_69 => sigmoid_13
# Graph fragment:
#   %buf191 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=buf191]
#   %arg256_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg256_1]
#   %add_126 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_126]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_126,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_127 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_126, %add_127), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   %convolution_66 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_13, %arg253_1, %arg254_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_66,), kwargs = {})
#   %exp_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_40,), kwargs = {})
#   %add_128 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_40, 1), kwargs = {})
#   %div_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_66, %add_128), kwargs = {})
#   %convolution_67 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_40, %arg255_1, %arg256_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_67,), kwargs = {})
#   %mul_93 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_13, %div_39), kwargs = {})
#   return %mul_93
triton_poi_fused_convolution_mean_mul_sigmoid_silu_57 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_57', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_57', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1819776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_57(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 151200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zq/czqito5h4inxuutcsddtu5tichytjwtqbozzlk647uvnfmdaal5s.py
# Topologically Sorted Source Nodes: [input_123, result_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_123 => add_129, add_130, mul_94, mul_95, rsqrt_40, sub_40, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323, unsqueeze_324, unsqueeze_325, unsqueeze_326, unsqueeze_327
#   result_8 => add_131
# Graph fragment:
#   %convolution_68 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=convolution_68]
#   %arg258_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg258_1]
#   %arg259_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg259_1]
#   %arg260_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg260_1]
#   %arg261_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg261_1]
#   %add_121 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=add_121]
#   %unsqueeze_320 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg258_1, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_68, %unsqueeze_321), kwargs = {})
#   %add_129 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg259_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_129,), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %mul_94 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_323), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg260_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %mul_95 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_94, %unsqueeze_325), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg261_1, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %add_130 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %unsqueeze_327), kwargs = {})
#   %add_131 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_130, %add_121), kwargs = {})
#   return %add_131
triton_poi_fused__native_batch_norm_legit_no_training_add_58 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_58', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_58', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 404992}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_58(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 112)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x2), xmask)
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 1e-05, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = libdevice.rsqrt(tmp5)
    tmp7 = tmp2 * tmp6
    tmp9 = tmp7 * tmp8
    tmp11 = tmp9 + tmp10
    tmp13 = tmp11 + tmp12
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kd/ckdqv5oezewdayjjcls3qlinocwnlw5e5vmqmfbbrqjlnc7jboto.py
# Topologically Sorted Source Nodes: [input_146, input_147, scale_80], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_146 => add_155, add_156, mul_112, mul_113, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_147 => add_157, div_48, exp_48, neg_48
#   scale_80 => mean_16
# Graph fragment:
#   %convolution_80 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=convolution_80]
#   %arg306_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg306_1]
#   %arg307_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg307_1]
#   %arg308_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg308_1]
#   %arg309_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg309_1]
#   %add_156 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=add_156]
#   %buf228 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf228]
#   %unsqueeze_384 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg306_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_80, %unsqueeze_385), kwargs = {})
#   %add_155 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg307_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_155,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_112 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg308_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_113 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_112, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg309_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_156 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_113, %unsqueeze_391), kwargs = {})
#   %neg_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_156,), kwargs = {})
#   %exp_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_157 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_156, %add_157), kwargs = {})
#   %mean_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_48, [-1, -2], True), kwargs = {})
#   return %add_156,%buf228,%mean_16
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 532224, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 672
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 672*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1, 1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr0 + (x0 + 672*r0_1), tmp11, xmask)
    tl.store(in_out_ptr1 + (x0), tmp22, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oo/cood7e2253xkshythqhmisfr67feytw5o3rbqvqvt7xsvkakw7am.py
# Topologically Sorted Source Nodes: [input_147, scale_80, scale_81, scale_82, scale_83, scale_84, input_148], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_147 => add_157, div_48, exp_48, neg_48
#   input_148 => mul_114
#   scale_80 => mean_16
#   scale_81 => convolution_81
#   scale_82 => add_158, div_49, exp_49, neg_49
#   scale_83 => convolution_82
#   scale_84 => sigmoid_16
# Graph fragment:
#   %buf232 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=buf232]
#   %arg313_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg313_1]
#   %add_156 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=add_156]
#   %neg_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_156,), kwargs = {})
#   %exp_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_157 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_156, %add_157), kwargs = {})
#   %mean_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_48, [-1, -2], True), kwargs = {})
#   %convolution_81 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_16, %arg310_1, %arg311_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_49 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_81,), kwargs = {})
#   %exp_49 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_49,), kwargs = {})
#   %add_158 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_49, 1), kwargs = {})
#   %div_49 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_81, %add_158), kwargs = {})
#   %convolution_82 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_49, %arg312_1, %arg313_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_82,), kwargs = {})
#   %mul_114 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_16, %div_48), kwargs = {})
#   return %mul_114
triton_poi_fused_convolution_mean_mul_sigmoid_silu_60 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_60', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 521472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_60(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qt/cqtt2cp74wraqxhrfdlxgmb2iwn3lw3c7ij4g6bjqcxfmk5qayfv.py
# Topologically Sorted Source Nodes: [input_150], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_150 => add_159, add_160, mul_115, mul_116, rsqrt_49, sub_49, unsqueeze_392, unsqueeze_393, unsqueeze_394, unsqueeze_395, unsqueeze_396, unsqueeze_397, unsqueeze_398, unsqueeze_399
# Graph fragment:
#   %convolution_83 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=convolution_83]
#   %arg315_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg315_1]
#   %arg316_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg316_1]
#   %arg317_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg317_1]
#   %arg318_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg318_1]
#   %unsqueeze_392 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg315_1, -1), kwargs = {})
#   %unsqueeze_393 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_392, -1), kwargs = {})
#   %sub_49 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_83, %unsqueeze_393), kwargs = {})
#   %add_159 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg316_1, 1e-05), kwargs = {})
#   %rsqrt_49 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_159,), kwargs = {})
#   %unsqueeze_394 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_49, -1), kwargs = {})
#   %unsqueeze_395 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_394, -1), kwargs = {})
#   %mul_115 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %unsqueeze_395), kwargs = {})
#   %unsqueeze_396 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg317_1, -1), kwargs = {})
#   %unsqueeze_397 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_396, -1), kwargs = {})
#   %mul_116 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_115, %unsqueeze_397), kwargs = {})
#   %unsqueeze_398 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg318_1, -1), kwargs = {})
#   %unsqueeze_399 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_398, -1), kwargs = {})
#   %add_160 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_116, %unsqueeze_399), kwargs = {})
#   return %add_160
triton_poi_fused__native_batch_norm_legit_no_training_61 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_61', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_61', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 150528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_61(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 192)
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


# kernel path: /workspace/work/survey/cache/cc/cccs44fs42nvygqwohtbdstl7bqjn765zywk4go5n3hbrsxkbndq.py
# Topologically Sorted Source Nodes: [input_152, input_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_152 => add_161, add_162, mul_117, mul_118, rsqrt_50, sub_50, unsqueeze_400, unsqueeze_401, unsqueeze_402, unsqueeze_403, unsqueeze_404, unsqueeze_405, unsqueeze_406, unsqueeze_407
#   input_153 => add_163, div_50, exp_50, neg_50
# Graph fragment:
#   %convolution_84 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=convolution_84]
#   %arg320_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg320_1]
#   %arg321_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg321_1]
#   %arg322_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg322_1]
#   %arg323_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg323_1]
#   %add_162 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_162]
#   %unsqueeze_400 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg320_1, -1), kwargs = {})
#   %unsqueeze_401 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_400, -1), kwargs = {})
#   %sub_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_84, %unsqueeze_401), kwargs = {})
#   %add_161 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg321_1, 1e-05), kwargs = {})
#   %rsqrt_50 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_161,), kwargs = {})
#   %unsqueeze_402 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_50, -1), kwargs = {})
#   %unsqueeze_403 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_402, -1), kwargs = {})
#   %mul_117 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_50, %unsqueeze_403), kwargs = {})
#   %unsqueeze_404 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg322_1, -1), kwargs = {})
#   %unsqueeze_405 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_404, -1), kwargs = {})
#   %mul_118 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_117, %unsqueeze_405), kwargs = {})
#   %unsqueeze_406 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg323_1, -1), kwargs = {})
#   %unsqueeze_407 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_406, -1), kwargs = {})
#   %add_162 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_118, %unsqueeze_407), kwargs = {})
#   %neg_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_162,), kwargs = {})
#   %exp_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_50,), kwargs = {})
#   %add_163 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_50, 1), kwargs = {})
#   %div_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_162, %add_163), kwargs = {})
#   return %add_162,%div_50
triton_poi_fused__native_batch_norm_legit_no_training_silu_62 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_62', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_62', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 903168}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_62(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 1152)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yu/cyuefz57b4olf4mzeqzk3mzsout4km3aha65thhrmoebj54ltfih.py
# Topologically Sorted Source Nodes: [input_155, input_156, scale_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_155 => add_164, add_165, mul_119, mul_120, rsqrt_51, sub_51, unsqueeze_408, unsqueeze_409, unsqueeze_410, unsqueeze_411, unsqueeze_412, unsqueeze_413, unsqueeze_414, unsqueeze_415
#   input_156 => add_166, div_51, exp_51, neg_51
#   scale_85 => mean_17
# Graph fragment:
#   %convolution_85 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=convolution_85]
#   %arg325_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg325_1]
#   %arg326_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg327_1]
#   %arg328_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %add_165 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_165]
#   %buf241 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1152, 1152]cuda:0" = PlaceHolder[target=buf241]
#   %unsqueeze_408 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg325_1, -1), kwargs = {})
#   %unsqueeze_409 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_408, -1), kwargs = {})
#   %sub_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_85, %unsqueeze_409), kwargs = {})
#   %add_164 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg326_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_164,), kwargs = {})
#   %unsqueeze_410 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_411 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, -1), kwargs = {})
#   %mul_119 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %unsqueeze_411), kwargs = {})
#   %unsqueeze_412 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg327_1, -1), kwargs = {})
#   %unsqueeze_413 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_412, -1), kwargs = {})
#   %mul_120 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_119, %unsqueeze_413), kwargs = {})
#   %unsqueeze_414 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg328_1, -1), kwargs = {})
#   %unsqueeze_415 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_414, -1), kwargs = {})
#   %add_165 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_120, %unsqueeze_415), kwargs = {})
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_165,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_166 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_165, %add_166), kwargs = {})
#   %mean_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_51, [-1, -2], True), kwargs = {})
#   return %add_165,%buf241,%mean_17
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 912384, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1152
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 1152*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1, 1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr0 + (x0 + 1152*r0_1), tmp11, xmask)
    tl.store(in_out_ptr1 + (x0), tmp22, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lg/clgtklmr7qzbknh364sselrbaqj3yzvwqcvsf7bj7zq6b3cv7d5c.py
# Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_156 => add_166, div_51, exp_51, neg_51
#   scale_85 => mean_17
#   scale_86 => convolution_86
#   scale_87 => add_167, div_52, exp_52, neg_52
# Graph fragment:
#   %buf243 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0" = PlaceHolder[target=buf243]
#   %arg330_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg330_1]
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_165,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_166 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_165, %add_166), kwargs = {})
#   %mean_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_51, [-1, -2], True), kwargs = {})
#   %convolution_86 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_17, %arg329_1, %arg330_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_86,), kwargs = {})
#   %exp_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_52,), kwargs = {})
#   %add_167 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_52, 1), kwargs = {})
#   %div_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_86, %add_167), kwargs = {})
#   return %div_52
triton_poi_fused_convolution_mean_silu_64 = async_compile.triton('triton_poi_fused_convolution_mean_silu_64', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_64', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_64(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 48
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/34/c34xppvpzh4bb2sr7xmt6zppe4xitvbpujobbccxcraka272ycxt.py
# Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87, scale_88, scale_89, input_157], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_156 => add_166, div_51, exp_51, neg_51
#   input_157 => mul_121
#   scale_85 => mean_17
#   scale_86 => convolution_86
#   scale_87 => add_167, div_52, exp_52, neg_52
#   scale_88 => convolution_87
#   scale_89 => sigmoid_17
# Graph fragment:
#   %buf245 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0" = PlaceHolder[target=buf245]
#   %arg332_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg332_1]
#   %add_165 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_165]
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_165,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_166 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_165, %add_166), kwargs = {})
#   %mean_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_51, [-1, -2], True), kwargs = {})
#   %convolution_86 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_17, %arg329_1, %arg330_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_86,), kwargs = {})
#   %exp_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_52,), kwargs = {})
#   %add_167 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_52, 1), kwargs = {})
#   %div_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_86, %add_167), kwargs = {})
#   %convolution_87 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_52, %arg331_1, %arg332_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_87,), kwargs = {})
#   %mul_121 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_17, %div_51), kwargs = {})
#   return %mul_121
triton_poi_fused_convolution_mean_mul_sigmoid_silu_65 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_65', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_65', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 893952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_65(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 1152)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2n/c2net346yrq3dp4qojmkzx6oiqj7ygkzkppf6ew5zjibvtdizo3i.py
# Topologically Sorted Source Nodes: [input_159, result_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_159 => add_168, add_169, mul_122, mul_123, rsqrt_52, sub_52, unsqueeze_416, unsqueeze_417, unsqueeze_418, unsqueeze_419, unsqueeze_420, unsqueeze_421, unsqueeze_422, unsqueeze_423
#   result_11 => add_170
# Graph fragment:
#   %convolution_88 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=convolution_88]
#   %arg334_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg334_1]
#   %arg335_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg335_1]
#   %arg336_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg336_1]
#   %arg337_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg337_1]
#   %add_160 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=add_160]
#   %unsqueeze_416 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg334_1, -1), kwargs = {})
#   %unsqueeze_417 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_416, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_88, %unsqueeze_417), kwargs = {})
#   %add_168 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg335_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_168,), kwargs = {})
#   %unsqueeze_418 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_419 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_418, -1), kwargs = {})
#   %mul_122 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_419), kwargs = {})
#   %unsqueeze_420 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg336_1, -1), kwargs = {})
#   %unsqueeze_421 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_420, -1), kwargs = {})
#   %mul_123 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_122, %unsqueeze_421), kwargs = {})
#   %unsqueeze_422 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg337_1, -1), kwargs = {})
#   %unsqueeze_423 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_422, -1), kwargs = {})
#   %add_169 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_123, %unsqueeze_423), kwargs = {})
#   %add_170 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_169, %add_160), kwargs = {})
#   return %add_170
triton_poi_fused__native_batch_norm_legit_no_training_add_66 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_66', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_66', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 199680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_66(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 192)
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
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/li/clirsjgv325t3t5bwkw7h7qg22mt5casnahspiijouh4avghbnxt.py
# Topologically Sorted Source Nodes: [input_195], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_195 => add_208, add_209, mul_150, mul_151, rsqrt_64, sub_64, unsqueeze_512, unsqueeze_513, unsqueeze_514, unsqueeze_515, unsqueeze_516, unsqueeze_517, unsqueeze_518, unsqueeze_519
# Graph fragment:
#   %convolution_108 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=convolution_108]
#   %arg410_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg410_1]
#   %arg411_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg411_1]
#   %arg412_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg412_1]
#   %arg413_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg413_1]
#   %unsqueeze_512 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg410_1, -1), kwargs = {})
#   %unsqueeze_513 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_512, -1), kwargs = {})
#   %sub_64 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_108, %unsqueeze_513), kwargs = {})
#   %add_208 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg411_1, 1e-05), kwargs = {})
#   %rsqrt_64 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_208,), kwargs = {})
#   %unsqueeze_514 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_64, -1), kwargs = {})
#   %unsqueeze_515 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_514, -1), kwargs = {})
#   %mul_150 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_64, %unsqueeze_515), kwargs = {})
#   %unsqueeze_516 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg412_1, -1), kwargs = {})
#   %unsqueeze_517 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_516, -1), kwargs = {})
#   %mul_151 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_150, %unsqueeze_517), kwargs = {})
#   %unsqueeze_518 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg413_1, -1), kwargs = {})
#   %unsqueeze_519 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_518, -1), kwargs = {})
#   %add_209 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_151, %unsqueeze_519), kwargs = {})
#   return %add_209
triton_poi_fused__native_batch_norm_legit_no_training_67 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_67', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_67', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 250880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_67(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 20480
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 320)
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


# kernel path: /workspace/work/survey/cache/6l/c6lwvibllvkrl7zbwgdz4pccv7fmed3p2ykykjnhglzayrxwpccc.py
# Topologically Sorted Source Nodes: [input_197, input_198], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_197 => add_210, add_211, mul_152, mul_153, rsqrt_65, sub_65, unsqueeze_520, unsqueeze_521, unsqueeze_522, unsqueeze_523, unsqueeze_524, unsqueeze_525, unsqueeze_526, unsqueeze_527
#   input_198 => add_212, div_65, exp_65, neg_65
# Graph fragment:
#   %convolution_109 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=convolution_109]
#   %arg415_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg415_1]
#   %arg416_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg416_1]
#   %arg417_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg417_1]
#   %arg418_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg418_1]
#   %add_211 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_211]
#   %unsqueeze_520 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg415_1, -1), kwargs = {})
#   %unsqueeze_521 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_520, -1), kwargs = {})
#   %sub_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_109, %unsqueeze_521), kwargs = {})
#   %add_210 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg416_1, 1e-05), kwargs = {})
#   %rsqrt_65 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_210,), kwargs = {})
#   %unsqueeze_522 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_65, -1), kwargs = {})
#   %unsqueeze_523 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_522, -1), kwargs = {})
#   %mul_152 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_523), kwargs = {})
#   %unsqueeze_524 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg417_1, -1), kwargs = {})
#   %unsqueeze_525 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_524, -1), kwargs = {})
#   %mul_153 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_152, %unsqueeze_525), kwargs = {})
#   %unsqueeze_526 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg418_1, -1), kwargs = {})
#   %unsqueeze_527 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_526, -1), kwargs = {})
#   %add_211 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_153, %unsqueeze_527), kwargs = {})
#   %neg_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_211,), kwargs = {})
#   %exp_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_65,), kwargs = {})
#   %add_212 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_65, 1), kwargs = {})
#   %div_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_211, %add_212), kwargs = {})
#   return %add_211,%div_65
triton_poi_fused__native_batch_norm_legit_no_training_silu_68 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_68', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_68', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1505280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_68(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 122880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 1920)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4i/c4iq2tlfagbey6goqjdrdbzhbffom7mx33gyibgp24fglwp3b4eu.py
# Topologically Sorted Source Nodes: [input_200, input_201, scale_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_200 => add_213, add_214, mul_154, mul_155, rsqrt_66, sub_66, unsqueeze_528, unsqueeze_529, unsqueeze_530, unsqueeze_531, unsqueeze_532, unsqueeze_533, unsqueeze_534, unsqueeze_535
#   input_201 => add_215, div_66, exp_66, neg_66
#   scale_110 => mean_22
# Graph fragment:
#   %convolution_110 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=convolution_110]
#   %arg420_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg420_1]
#   %arg421_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg421_1]
#   %arg422_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg422_1]
#   %arg423_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg423_1]
#   %add_214 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_214]
#   %buf306 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1920, 1920]cuda:0" = PlaceHolder[target=buf306]
#   %unsqueeze_528 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg420_1, -1), kwargs = {})
#   %unsqueeze_529 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_528, -1), kwargs = {})
#   %sub_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_110, %unsqueeze_529), kwargs = {})
#   %add_213 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg421_1, 1e-05), kwargs = {})
#   %rsqrt_66 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_213,), kwargs = {})
#   %unsqueeze_530 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_66, -1), kwargs = {})
#   %unsqueeze_531 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_530, -1), kwargs = {})
#   %mul_154 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_66, %unsqueeze_531), kwargs = {})
#   %unsqueeze_532 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg422_1, -1), kwargs = {})
#   %unsqueeze_533 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_532, -1), kwargs = {})
#   %mul_155 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_154, %unsqueeze_533), kwargs = {})
#   %unsqueeze_534 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg423_1, -1), kwargs = {})
#   %unsqueeze_535 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_534, -1), kwargs = {})
#   %add_214 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_155, %unsqueeze_535), kwargs = {})
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_214,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_215 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_214, %add_215), kwargs = {})
#   %mean_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_66, [-1, -2], True), kwargs = {})
#   return %add_214,%buf306,%mean_22
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1520640, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 1920*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1, 1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr0 + (x0 + 1920*r0_1), tmp11, xmask)
    tl.store(in_out_ptr1 + (x0), tmp22, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/om/comrmhpmwbdiubmckdwalqkifae5d45b4bhhh3ppzxeu7osgvfy7.py
# Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_201 => add_215, div_66, exp_66, neg_66
#   scale_110 => mean_22
#   scale_111 => convolution_111
#   scale_112 => add_216, div_67, exp_67, neg_67
# Graph fragment:
#   %buf308 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0" = PlaceHolder[target=buf308]
#   %arg425_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg425_1]
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_214,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_215 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_214, %add_215), kwargs = {})
#   %mean_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_66, [-1, -2], True), kwargs = {})
#   %convolution_111 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_22, %arg424_1, %arg425_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_111,), kwargs = {})
#   %exp_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_67,), kwargs = {})
#   %add_216 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_67, 1), kwargs = {})
#   %div_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_111, %add_216), kwargs = {})
#   return %div_67
triton_poi_fused_convolution_mean_silu_70 = async_compile.triton('triton_poi_fused_convolution_mean_silu_70', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_70', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_70(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 80
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/g5/cg5tm75jo6mn2fhn75xkryptgwwmzkbkypqp35rt62kakwdr2zbo.py
# Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112, scale_113, scale_114, input_202], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_201 => add_215, div_66, exp_66, neg_66
#   input_202 => mul_156
#   scale_110 => mean_22
#   scale_111 => convolution_111
#   scale_112 => add_216, div_67, exp_67, neg_67
#   scale_113 => convolution_112
#   scale_114 => sigmoid_22
# Graph fragment:
#   %buf310 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0" = PlaceHolder[target=buf310]
#   %arg427_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg427_1]
#   %add_214 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_214]
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_214,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_215 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_214, %add_215), kwargs = {})
#   %mean_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_66, [-1, -2], True), kwargs = {})
#   %convolution_111 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_22, %arg424_1, %arg425_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_111,), kwargs = {})
#   %exp_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_67,), kwargs = {})
#   %add_216 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_67, 1), kwargs = {})
#   %div_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_111, %add_216), kwargs = {})
#   %convolution_112 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_67, %arg426_1, %arg427_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_112,), kwargs = {})
#   %mul_156 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_22, %div_66), kwargs = {})
#   return %mul_156
triton_poi_fused_convolution_mean_mul_sigmoid_silu_71 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_71', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_71', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1489920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_71(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 122880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 1920)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x2), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/47/c47ypbshbor56ync6mllyrlrsdtsrfjt7dgkdqjpl32iuntmdgq5.py
# Topologically Sorted Source Nodes: [input_204, result_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_204 => add_217, add_218, mul_157, mul_158, rsqrt_67, sub_67, unsqueeze_536, unsqueeze_537, unsqueeze_538, unsqueeze_539, unsqueeze_540, unsqueeze_541, unsqueeze_542, unsqueeze_543
#   result_15 => add_219
# Graph fragment:
#   %convolution_113 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=convolution_113]
#   %arg429_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg429_1]
#   %arg430_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg430_1]
#   %arg431_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg431_1]
#   %arg432_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg432_1]
#   %add_209 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=add_209]
#   %unsqueeze_536 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg429_1, -1), kwargs = {})
#   %unsqueeze_537 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_536, -1), kwargs = {})
#   %sub_67 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_113, %unsqueeze_537), kwargs = {})
#   %add_217 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg430_1, 1e-05), kwargs = {})
#   %rsqrt_67 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_217,), kwargs = {})
#   %unsqueeze_538 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_67, -1), kwargs = {})
#   %unsqueeze_539 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_538, -1), kwargs = {})
#   %mul_157 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_67, %unsqueeze_539), kwargs = {})
#   %unsqueeze_540 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg431_1, -1), kwargs = {})
#   %unsqueeze_541 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_540, -1), kwargs = {})
#   %mul_158 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_157, %unsqueeze_541), kwargs = {})
#   %unsqueeze_542 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg432_1, -1), kwargs = {})
#   %unsqueeze_543 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_542, -1), kwargs = {})
#   %add_218 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, %unsqueeze_543), kwargs = {})
#   %add_219 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_218, %add_209), kwargs = {})
#   return %add_219
triton_poi_fused__native_batch_norm_legit_no_training_add_72 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_72', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_72', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 332800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_72(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 20480
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 320)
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
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2k/c2kxhchmpgw62nf3siouj2ukqzmtxawwv5l2vvmjsl4g7sebjrdz.py
# Topologically Sorted Source Nodes: [input_206, input_207, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_206 => add_220, add_221, mul_159, mul_160, rsqrt_68, sub_68, unsqueeze_544, unsqueeze_545, unsqueeze_546, unsqueeze_547, unsqueeze_548, unsqueeze_549, unsqueeze_550, unsqueeze_551
#   input_207 => add_222, div_68, exp_68, neg_68
#   x => mean_23
# Graph fragment:
#   %convolution_114 : Tensor "f32[1, 1280, 8, 8][81920, 1, 10240, 1280]cuda:0" = PlaceHolder[target=convolution_114]
#   %arg434_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg434_1]
#   %arg435_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg435_1]
#   %arg436_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg436_1]
#   %arg437_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg437_1]
#   %add_221 : Tensor "f32[1, 1280, 8, 8][81920, 1, 10240, 1280]cuda:0" = PlaceHolder[target=add_221]
#   %buf316 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1280, 1280]cuda:0" = PlaceHolder[target=buf316]
#   %unsqueeze_544 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg434_1, -1), kwargs = {})
#   %unsqueeze_545 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_544, -1), kwargs = {})
#   %sub_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_114, %unsqueeze_545), kwargs = {})
#   %add_220 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg435_1, 1e-05), kwargs = {})
#   %rsqrt_68 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_220,), kwargs = {})
#   %unsqueeze_546 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_68, -1), kwargs = {})
#   %unsqueeze_547 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_546, -1), kwargs = {})
#   %mul_159 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_68, %unsqueeze_547), kwargs = {})
#   %unsqueeze_548 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg436_1, -1), kwargs = {})
#   %unsqueeze_549 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_548, -1), kwargs = {})
#   %mul_160 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_159, %unsqueeze_549), kwargs = {})
#   %unsqueeze_550 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg437_1, -1), kwargs = {})
#   %unsqueeze_551 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_550, -1), kwargs = {})
#   %add_221 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_160, %unsqueeze_551), kwargs = {})
#   %neg_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_221,), kwargs = {})
#   %exp_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_68,), kwargs = {})
#   %add_222 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_68, 1), kwargs = {})
#   %div_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_221, %add_222), kwargs = {})
#   %mean_23 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_68, [-1, -2], True), kwargs = {})
#   return %add_221,%buf316,%mean_23
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_73 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_73', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_73', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 358400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_73(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1280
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 1280*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1, 1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr1 + (x0), tmp22, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1 = args
        args.clear()
        assert_size_stride(arg1_1, (1, 3, 240, 240), (172800, 57600, 240, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((1, 3, 240, 240), (172800, 1, 720, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg1_1, buf0, 3, 57600, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg0_1, (32, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((32, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 96, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 32, 120, 120), (460800, 1, 3840, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            buf4 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_2.run(buf4, arg2_1, arg3_1, arg4_1, arg5_1, 460800, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (32, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_3, input_4], Original ATen: [aten.silu, aten.convolution]
            buf5 = extern_kernels.convolution(buf4, arg6_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=32, bias=None)
            assert_tensor_metadata(buf5, (1, 32, 120, 120), (460800, 1, 3840, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            del buf4
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_3.run(buf6, arg7_1, arg8_1, arg9_1, arg10_1, 460800, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            buf7 = empty_strided_cuda((1, 32, 1, 1, 113), (3616, 1, 3616, 3616, 32), torch.float32)
            # Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_4.run(buf6, buf7, 3616, 128, stream=raw_stream0)
            buf8 = empty_strided_cuda((1, 32, 1, 1), (32, 1, 32, 32), torch.float32)
            buf9 = reinterpret_tensor(buf8, (1, 32, 1, 1), (32, 1, 1, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_5.run(buf9, buf7, 32, 113, stream=raw_stream0)
            del buf7
            assert_size_stride(arg11_1, (8, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf10 = extern_kernels.convolution(buf9, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf10, (1, 8, 1, 1), (8, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf9
            assert_size_stride(arg12_1, (8, ), (1, ), 'input')
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_6.run(buf11, arg12_1, 8, stream=raw_stream0)
            del arg12_1
            assert_size_stride(arg13_1, (32, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg13_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 32, 1, 1), (32, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg13_1
            del buf11
            assert_size_stride(arg14_1, (32, ), (1, ), 'input')
            buf13 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3, scale_4, input_7], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_7.run(buf13, buf12, arg14_1, 460800, stream=raw_stream0)
            del arg14_1
            del buf12
            assert_size_stride(arg15_1, (16, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3, scale_4, input_7, input_8], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf14 = extern_kernels.convolution(buf13, arg15_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg15_1
            del buf13
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1, arg19_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_8.run(buf15, arg16_1, arg17_1, arg18_1, arg19_1, 230400, stream=raw_stream0)
            del arg16_1
            del arg17_1
            del arg18_1
            del arg19_1
            assert_size_stride(arg20_1, (16, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg20_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=16, bias=None)
            assert_tensor_metadata(buf16, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg20_1
            assert_size_stride_grouped((arg21_1, arg22_1, arg23_1, arg24_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [input_11], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_8.run(buf17, arg21_1, arg22_1, arg23_1, arg24_1, 230400, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            buf18 = empty_strided_cuda((1, 16, 1, 1, 113), (1808, 1, 1808, 1808, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_9.run(buf17, buf18, 1808, 128, stream=raw_stream0)
            buf19 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            buf20 = reinterpret_tensor(buf19, (1, 16, 1, 1), (16, 1, 1, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_10.run(buf20, buf18, 16, 113, stream=raw_stream0)
            del buf18
            assert_size_stride(arg25_1, (4, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12, scale_5, scale_6], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg25_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 4, 1, 1), (4, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            del buf20
            assert_size_stride(arg26_1, (4, ), (1, ), 'input')
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_11.run(buf22, arg26_1, 4, stream=raw_stream0)
            del arg26_1
            assert_size_stride(arg27_1, (16, 4, 1, 1), (4, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7, scale_8], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg27_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 16, 1, 1), (16, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg27_1
            del buf22
            assert_size_stride(arg28_1, (16, ), (1, ), 'input')
            buf24 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7, scale_8, scale_9, input_13], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_12.run(buf24, buf23, arg28_1, 230400, stream=raw_stream0)
            del arg28_1
            del buf23
            assert_size_stride(arg29_1, (16, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12, scale_5, scale_6, scale_7, scale_8, scale_9, input_13, input_14], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf25 = extern_kernels.convolution(buf24, arg29_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf25, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg29_1
            del buf24
            assert_size_stride_grouped((arg30_1, arg31_1, arg32_1, arg33_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf26 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [input_15, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_13.run(buf26, arg30_1, arg31_1, arg32_1, arg33_1, buf15, 230400, stream=raw_stream0)
            del arg30_1
            del arg31_1
            del arg32_1
            del arg33_1
            del buf15
            assert_size_stride(arg34_1, (96, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, result, input_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf27 = extern_kernels.convolution(buf26, arg34_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (1, 96, 120, 120), (1382400, 1, 11520, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg34_1
            del buf26
            assert_size_stride_grouped((arg35_1, arg36_1, arg37_1, arg38_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf28 = buf27; del buf27  # reuse
            buf29 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [input_17, input_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_14.run(buf29, arg35_1, arg36_1, arg37_1, arg38_1, 1382400, stream=raw_stream0)
            del arg35_1
            del arg36_1
            del arg37_1
            del arg38_1
            assert_size_stride(arg39_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten.silu, aten.convolution]
            buf30 = extern_kernels.convolution(buf29, arg39_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf30, (1, 96, 60, 60), (345600, 1, 5760, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg39_1
            del buf29
            assert_size_stride_grouped((arg40_1, arg41_1, arg42_1, arg43_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf31 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_15.run(buf31, arg40_1, arg41_1, arg42_1, arg43_1, 345600, stream=raw_stream0)
            del arg40_1
            del arg41_1
            del arg42_1
            del arg43_1
            buf32 = empty_strided_cuda((1, 96, 1, 1, 29), (2784, 1, 2784, 2784, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_16.run(buf31, buf32, 2784, 125, stream=raw_stream0)
            buf33 = empty_strided_cuda((1, 96, 1, 1), (96, 1, 96, 96), torch.float32)
            buf34 = reinterpret_tensor(buf33, (1, 96, 1, 1), (96, 1, 1, 1), 0); del buf33  # reuse
            # Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_17.run(buf34, buf32, 96, 29, stream=raw_stream0)
            del buf32
            assert_size_stride(arg44_1, (4, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, scale_10, scale_11], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf35 = extern_kernels.convolution(buf34, arg44_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 4, 1, 1), (4, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg44_1
            del buf34
            assert_size_stride(arg45_1, (4, ), (1, ), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [input_21, scale_10, scale_11, scale_12], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_11.run(buf36, arg45_1, 4, stream=raw_stream0)
            del arg45_1
            assert_size_stride(arg46_1, (96, 4, 1, 1), (4, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, scale_10, scale_11, scale_12, scale_13], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf37 = extern_kernels.convolution(buf36, arg46_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf37, (1, 96, 1, 1), (96, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            del buf36
            assert_size_stride(arg47_1, (96, ), (1, ), 'input')
            buf38 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_21, scale_10, scale_11, scale_12, scale_13, scale_14, input_22], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_18.run(buf38, buf37, arg47_1, 345600, stream=raw_stream0)
            del arg47_1
            del buf37
            assert_size_stride(arg48_1, (24, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, scale_10, scale_11, scale_12, scale_13, scale_14, input_22, input_23], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf39 = extern_kernels.convolution(buf38, arg48_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf39, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg48_1
            del buf38
            assert_size_stride_grouped((arg49_1, arg50_1, arg51_1, arg52_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf40 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_19.run(buf40, arg49_1, arg50_1, arg51_1, arg52_1, 86400, stream=raw_stream0)
            del arg49_1
            del arg50_1
            del arg51_1
            del arg52_1
            assert_size_stride(arg53_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_25], Original ATen: [aten.convolution]
            buf41 = extern_kernels.convolution(buf40, arg53_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf41, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg53_1
            assert_size_stride_grouped((arg54_1, arg55_1, arg56_1, arg57_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf42 = buf41; del buf41  # reuse
            buf43 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [input_26, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_20.run(buf43, arg54_1, arg55_1, arg56_1, arg57_1, 518400, stream=raw_stream0)
            del arg54_1
            del arg55_1
            del arg56_1
            del arg57_1
            assert_size_stride(arg58_1, (144, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.silu, aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg58_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf44, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg58_1
            del buf43
            assert_size_stride_grouped((arg59_1, arg60_1, arg61_1, arg62_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_21.run(buf45, arg59_1, arg60_1, arg61_1, arg62_1, 518400, stream=raw_stream0)
            del arg59_1
            del arg60_1
            del arg61_1
            del arg62_1
            buf46 = empty_strided_cuda((1, 144, 1, 1, 29), (4176, 1, 4176, 4176, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_22.run(buf45, buf46, 4176, 125, stream=raw_stream0)
            buf47 = empty_strided_cuda((1, 144, 1, 1), (144, 1, 144, 144), torch.float32)
            buf48 = reinterpret_tensor(buf47, (1, 144, 1, 1), (144, 1, 1, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_23.run(buf48, buf46, 144, 29, stream=raw_stream0)
            assert_size_stride(arg63_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, scale_15, scale_16], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf49 = extern_kernels.convolution(buf48, arg63_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf49, (1, 6, 1, 1), (6, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg63_1
            del buf48
            assert_size_stride(arg64_1, (6, ), (1, ), 'input')
            buf50 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_24.run(buf50, arg64_1, 6, stream=raw_stream0)
            del arg64_1
            assert_size_stride(arg65_1, (144, 6, 1, 1), (6, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17, scale_18], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf51 = extern_kernels.convolution(buf50, arg65_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf51, (1, 144, 1, 1), (144, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg65_1
            del buf50
            assert_size_stride(arg66_1, (144, ), (1, ), 'input')
            buf52 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17, scale_18, scale_19, input_31], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_25.run(buf52, buf51, arg66_1, 518400, stream=raw_stream0)
            del arg66_1
            assert_size_stride(arg67_1, (24, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, scale_15, scale_16, scale_17, scale_18, scale_19, input_31, input_32], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf53 = extern_kernels.convolution(buf52, arg67_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf53, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg67_1
            del buf52
            assert_size_stride_grouped((arg68_1, arg69_1, arg70_1, arg71_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf54 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [input_33, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_26.run(buf54, arg68_1, arg69_1, arg70_1, arg71_1, buf40, 86400, stream=raw_stream0)
            del arg68_1
            del arg69_1
            del arg70_1
            del arg71_1
            del buf40
            assert_size_stride(arg72_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_34], Original ATen: [aten.convolution]
            buf55 = extern_kernels.convolution(buf54, arg72_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf55, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg72_1
            assert_size_stride_grouped((arg73_1, arg74_1, arg75_1, arg76_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf56 = buf55; del buf55  # reuse
            buf57 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [input_35, input_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_20.run(buf57, arg73_1, arg74_1, arg75_1, arg76_1, 518400, stream=raw_stream0)
            del arg73_1
            del arg74_1
            del arg75_1
            del arg76_1
            assert_size_stride(arg77_1, (144, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_36, input_37], Original ATen: [aten.silu, aten.convolution]
            buf58 = extern_kernels.convolution(buf57, arg77_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf58, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            del buf57
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1, arg81_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf59 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_21.run(buf59, arg78_1, arg79_1, arg80_1, arg81_1, 518400, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            del arg81_1
            buf60 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_22.run(buf59, buf60, 4176, 125, stream=raw_stream0)
            buf61 = reinterpret_tensor(buf51, (1, 144, 1, 1), (144, 1, 144, 144), 0); del buf51  # reuse
            buf62 = reinterpret_tensor(buf61, (1, 144, 1, 1), (144, 1, 1, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_23.run(buf62, buf60, 144, 29, stream=raw_stream0)
            del buf60
            assert_size_stride(arg82_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, scale_20, scale_21], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf63 = extern_kernels.convolution(buf62, arg82_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf63, (1, 6, 1, 1), (6, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            del buf62
            assert_size_stride(arg83_1, (6, ), (1, ), 'input')
            buf64 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20, scale_21, scale_22], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_24.run(buf64, arg83_1, 6, stream=raw_stream0)
            del arg83_1
            assert_size_stride(arg84_1, (144, 6, 1, 1), (6, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, scale_20, scale_21, scale_22, scale_23], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf65 = extern_kernels.convolution(buf64, arg84_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf65, (1, 144, 1, 1), (144, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg84_1
            del buf64
            assert_size_stride(arg85_1, (144, ), (1, ), 'input')
            buf66 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20, scale_21, scale_22, scale_23, scale_24, input_40], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_25.run(buf66, buf65, arg85_1, 518400, stream=raw_stream0)
            del arg85_1
            assert_size_stride(arg86_1, (24, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, scale_20, scale_21, scale_22, scale_23, scale_24, input_40, input_41], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf67 = extern_kernels.convolution(buf66, arg86_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf67, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            del buf66
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1, arg90_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf68 = buf67; del buf67  # reuse
            # Topologically Sorted Source Nodes: [input_42, result_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_26.run(buf68, arg87_1, arg88_1, arg89_1, arg90_1, buf54, 86400, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            del arg90_1
            del buf54
            assert_size_stride(arg91_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, result_2, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf69 = extern_kernels.convolution(buf68, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf69, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf68
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = buf69; del buf69  # reuse
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_44, input_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_20.run(buf71, arg92_1, arg93_1, arg94_1, arg95_1, 518400, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            assert_size_stride(arg96_1, (144, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45, input_46], Original ATen: [aten.silu, aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg96_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf72, (1, 144, 30, 30), (129600, 1, 4320, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            del buf71
            assert_size_stride_grouped((arg97_1, arg98_1, arg99_1, arg100_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf73 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf73, arg97_1, arg98_1, arg99_1, arg100_1, 129600, stream=raw_stream0)
            del arg100_1
            del arg97_1
            del arg98_1
            del arg99_1
            buf74 = empty_strided_cuda((1, 144, 1, 1, 8), (1152, 1, 1152, 1152, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_28.run(buf73, buf74, 1152, 113, stream=raw_stream0)
            buf75 = reinterpret_tensor(buf65, (1, 144, 1, 1), (144, 1, 144, 144), 0); del buf65  # reuse
            buf76 = reinterpret_tensor(buf75, (1, 144, 1, 1), (144, 1, 1, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_29.run(buf76, buf74, 144, 8, stream=raw_stream0)
            assert_size_stride(arg101_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, scale_25, scale_26], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf77 = extern_kernels.convolution(buf76, arg101_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf77, (1, 6, 1, 1), (6, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg101_1
            del buf76
            assert_size_stride(arg102_1, (6, ), (1, ), 'input')
            buf78 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [input_48, scale_25, scale_26, scale_27], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_24.run(buf78, arg102_1, 6, stream=raw_stream0)
            del arg102_1
            assert_size_stride(arg103_1, (144, 6, 1, 1), (6, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, scale_25, scale_26, scale_27, scale_28], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf79 = extern_kernels.convolution(buf78, arg103_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 144, 1, 1), (144, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg103_1
            del buf78
            assert_size_stride(arg104_1, (144, ), (1, ), 'input')
            buf80 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [input_48, scale_25, scale_26, scale_27, scale_28, scale_29, input_49], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_30.run(buf80, buf79, arg104_1, 129600, stream=raw_stream0)
            del arg104_1
            del buf79
            assert_size_stride(arg105_1, (40, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, scale_25, scale_26, scale_27, scale_28, scale_29, input_49, input_50], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf81 = extern_kernels.convolution(buf80, arg105_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf81, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg105_1
            del buf80
            assert_size_stride_grouped((arg106_1, arg107_1, arg108_1, arg109_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf82 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_31.run(buf82, arg106_1, arg107_1, arg108_1, arg109_1, 36000, stream=raw_stream0)
            del arg106_1
            del arg107_1
            del arg108_1
            del arg109_1
            assert_size_stride(arg110_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_52], Original ATen: [aten.convolution]
            buf83 = extern_kernels.convolution(buf82, arg110_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf83, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg110_1
            assert_size_stride_grouped((arg111_1, arg112_1, arg113_1, arg114_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf84 = buf83; del buf83  # reuse
            buf85 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_32.run(buf85, arg111_1, arg112_1, arg113_1, arg114_1, 216000, stream=raw_stream0)
            del arg111_1
            del arg112_1
            del arg113_1
            del arg114_1
            assert_size_stride(arg115_1, (240, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten.silu, aten.convolution]
            buf86 = extern_kernels.convolution(buf85, arg115_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf86, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg115_1
            del buf85
            assert_size_stride_grouped((arg116_1, arg117_1, arg118_1, arg119_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf87 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_33.run(buf87, arg116_1, arg117_1, arg118_1, arg119_1, 216000, stream=raw_stream0)
            del arg116_1
            del arg117_1
            del arg118_1
            del arg119_1
            buf88 = empty_strided_cuda((1, 240, 1, 1, 8), (1920, 1, 1920, 1920, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_34.run(buf87, buf88, 1920, 113, stream=raw_stream0)
            buf89 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            buf90 = reinterpret_tensor(buf89, (1, 240, 1, 1), (240, 1, 1, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_35.run(buf90, buf88, 240, 8, stream=raw_stream0)
            assert_size_stride(arg120_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57, scale_30, scale_31], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf91 = extern_kernels.convolution(buf90, arg120_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf91, (1, 10, 1, 1), (10, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg120_1
            del buf90
            assert_size_stride(arg121_1, (10, ), (1, ), 'input')
            buf92 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_36.run(buf92, arg121_1, 10, stream=raw_stream0)
            del arg121_1
            assert_size_stride(arg122_1, (240, 10, 1, 1), (10, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32, scale_33], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg122_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 240, 1, 1), (240, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg122_1
            del buf92
            assert_size_stride(arg123_1, (240, ), (1, ), 'input')
            buf94 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32, scale_33, scale_34, input_58], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_37.run(buf94, buf93, arg123_1, 216000, stream=raw_stream0)
            del arg123_1
            assert_size_stride(arg124_1, (40, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57, scale_30, scale_31, scale_32, scale_33, scale_34, input_58, input_59], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf95 = extern_kernels.convolution(buf94, arg124_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf95, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg124_1
            del buf94
            assert_size_stride_grouped((arg125_1, arg126_1, arg127_1, arg128_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf96 = buf95; del buf95  # reuse
            # Topologically Sorted Source Nodes: [input_60, result_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_38.run(buf96, arg125_1, arg126_1, arg127_1, arg128_1, buf82, 36000, stream=raw_stream0)
            del arg125_1
            del arg126_1
            del arg127_1
            del arg128_1
            del buf82
            assert_size_stride(arg129_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_61], Original ATen: [aten.convolution]
            buf97 = extern_kernels.convolution(buf96, arg129_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf97, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg129_1
            assert_size_stride_grouped((arg130_1, arg131_1, arg132_1, arg133_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf98 = buf97; del buf97  # reuse
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_32.run(buf99, arg130_1, arg131_1, arg132_1, arg133_1, 216000, stream=raw_stream0)
            del arg130_1
            del arg131_1
            del arg132_1
            del arg133_1
            assert_size_stride(arg134_1, (240, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_63, input_64], Original ATen: [aten.silu, aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg134_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf100, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg134_1
            del buf99
            assert_size_stride_grouped((arg135_1, arg136_1, arg137_1, arg138_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf100; del buf100  # reuse
            # Topologically Sorted Source Nodes: [input_65], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_33.run(buf101, arg135_1, arg136_1, arg137_1, arg138_1, 216000, stream=raw_stream0)
            del arg135_1
            del arg136_1
            del arg137_1
            del arg138_1
            buf102 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_34.run(buf101, buf102, 1920, 113, stream=raw_stream0)
            buf103 = reinterpret_tensor(buf93, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf93  # reuse
            buf104 = reinterpret_tensor(buf103, (1, 240, 1, 1), (240, 1, 1, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_35.run(buf104, buf102, 240, 8, stream=raw_stream0)
            assert_size_stride(arg139_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66, scale_35, scale_36], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf105 = extern_kernels.convolution(buf104, arg139_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 10, 1, 1), (10, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg139_1
            del buf104
            assert_size_stride(arg140_1, (10, ), (1, ), 'input')
            buf106 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35, scale_36, scale_37], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_36.run(buf106, arg140_1, 10, stream=raw_stream0)
            del arg140_1
            assert_size_stride(arg141_1, (240, 10, 1, 1), (10, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66, scale_35, scale_36, scale_37, scale_38], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf107 = extern_kernels.convolution(buf106, arg141_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 240, 1, 1), (240, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg141_1
            del buf106
            assert_size_stride(arg142_1, (240, ), (1, ), 'input')
            buf108 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35, scale_36, scale_37, scale_38, scale_39, input_67], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_37.run(buf108, buf107, arg142_1, 216000, stream=raw_stream0)
            del arg142_1
            assert_size_stride(arg143_1, (40, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66, scale_35, scale_36, scale_37, scale_38, scale_39, input_67, input_68], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf109 = extern_kernels.convolution(buf108, arg143_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf109, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg143_1
            del buf108
            assert_size_stride_grouped((arg144_1, arg145_1, arg146_1, arg147_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf110 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [input_69, result_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_38.run(buf110, arg144_1, arg145_1, arg146_1, arg147_1, buf96, 36000, stream=raw_stream0)
            del arg144_1
            del arg145_1
            del arg146_1
            del arg147_1
            del buf96
            assert_size_stride(arg148_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, result_4, input_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf111 = extern_kernels.convolution(buf110, arg148_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf111, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg148_1
            del buf110
            assert_size_stride_grouped((arg149_1, arg150_1, arg151_1, arg152_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf112 = buf111; del buf111  # reuse
            buf113 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_32.run(buf113, arg149_1, arg150_1, arg151_1, arg152_1, 216000, stream=raw_stream0)
            del arg149_1
            del arg150_1
            del arg151_1
            del arg152_1
            assert_size_stride(arg153_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_72, input_73], Original ATen: [aten.silu, aten.convolution]
            buf114 = extern_kernels.convolution(buf113, arg153_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf114, (1, 240, 15, 15), (54000, 1, 3600, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg153_1
            del buf113
            assert_size_stride_grouped((arg154_1, arg155_1, arg156_1, arg157_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf115 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [input_74], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_39.run(buf115, arg154_1, arg155_1, arg156_1, arg157_1, 54000, stream=raw_stream0)
            del arg154_1
            del arg155_1
            del arg156_1
            del arg157_1
            buf116 = empty_strided_cuda((1, 240, 1, 1, 2), (480, 1, 480, 480, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_40.run(buf115, buf116, 480, 113, stream=raw_stream0)
            buf117 = reinterpret_tensor(buf107, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf107  # reuse
            buf118 = reinterpret_tensor(buf117, (1, 240, 1, 1), (240, 1, 1, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_41.run(buf118, buf116, 240, 2, stream=raw_stream0)
            assert_size_stride(arg158_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_75, scale_40, scale_41], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf119 = extern_kernels.convolution(buf118, arg158_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf119, (1, 10, 1, 1), (10, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg158_1
            del buf118
            assert_size_stride(arg159_1, (10, ), (1, ), 'input')
            buf120 = buf119; del buf119  # reuse
            # Topologically Sorted Source Nodes: [input_75, scale_40, scale_41, scale_42], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_36.run(buf120, arg159_1, 10, stream=raw_stream0)
            del arg159_1
            assert_size_stride(arg160_1, (240, 10, 1, 1), (10, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_75, scale_40, scale_41, scale_42, scale_43], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf121 = extern_kernels.convolution(buf120, arg160_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf121, (1, 240, 1, 1), (240, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg160_1
            del buf120
            assert_size_stride(arg161_1, (240, ), (1, ), 'input')
            buf122 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_75, scale_40, scale_41, scale_42, scale_43, scale_44, input_76], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_42.run(buf122, buf121, arg161_1, 54000, stream=raw_stream0)
            del arg161_1
            del buf121
            assert_size_stride(arg162_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_75, scale_40, scale_41, scale_42, scale_43, scale_44, input_76, input_77], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf123 = extern_kernels.convolution(buf122, arg162_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf123, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg162_1
            del buf122
            assert_size_stride_grouped((arg163_1, arg164_1, arg165_1, arg166_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf124 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_78], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_43.run(buf124, arg163_1, arg164_1, arg165_1, arg166_1, 18000, stream=raw_stream0)
            del arg163_1
            del arg164_1
            del arg165_1
            del arg166_1
            assert_size_stride(arg167_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_79], Original ATen: [aten.convolution]
            buf125 = extern_kernels.convolution(buf124, arg167_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf125, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg167_1
            assert_size_stride_grouped((arg168_1, arg169_1, arg170_1, arg171_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf126 = buf125; del buf125  # reuse
            buf127 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [input_80, input_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_44.run(buf127, arg168_1, arg169_1, arg170_1, arg171_1, 108000, stream=raw_stream0)
            del arg168_1
            del arg169_1
            del arg170_1
            del arg171_1
            assert_size_stride(arg172_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_81, input_82], Original ATen: [aten.silu, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg172_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf128, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg172_1
            del buf127
            assert_size_stride_grouped((arg173_1, arg174_1, arg175_1, arg176_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf129 = buf128; del buf128  # reuse
            # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_45.run(buf129, arg173_1, arg174_1, arg175_1, arg176_1, 108000, stream=raw_stream0)
            del arg173_1
            del arg174_1
            del arg175_1
            del arg176_1
            buf130 = empty_strided_cuda((1, 480, 1, 1, 2), (960, 1, 960, 960, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_46.run(buf129, buf130, 960, 113, stream=raw_stream0)
            buf131 = reinterpret_tensor(buf116, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf116  # reuse
            buf132 = reinterpret_tensor(buf131, (1, 480, 1, 1), (480, 1, 1, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_47.run(buf132, buf130, 480, 2, stream=raw_stream0)
            assert_size_stride(arg177_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84, scale_45, scale_46], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf133 = extern_kernels.convolution(buf132, arg177_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf133, (1, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg177_1
            del buf132
            assert_size_stride(arg178_1, (20, ), (1, ), 'input')
            buf134 = buf133; del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_48.run(buf134, arg178_1, 20, stream=raw_stream0)
            del arg178_1
            assert_size_stride(arg179_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47, scale_48], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf135 = extern_kernels.convolution(buf134, arg179_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf135, (1, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg179_1
            del buf134
            assert_size_stride(arg180_1, (480, ), (1, ), 'input')
            buf136 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47, scale_48, scale_49, input_85], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_49.run(buf136, buf135, arg180_1, 108000, stream=raw_stream0)
            del arg180_1
            assert_size_stride(arg181_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84, scale_45, scale_46, scale_47, scale_48, scale_49, input_85, input_86], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf137 = extern_kernels.convolution(buf136, arg181_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf137, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg181_1
            del buf136
            assert_size_stride_grouped((arg182_1, arg183_1, arg184_1, arg185_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf138 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [input_87, result_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_50.run(buf138, arg182_1, arg183_1, arg184_1, arg185_1, buf124, 18000, stream=raw_stream0)
            del arg182_1
            del arg183_1
            del arg184_1
            del arg185_1
            del buf124
            assert_size_stride(arg186_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten.convolution]
            buf139 = extern_kernels.convolution(buf138, arg186_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf139, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1, arg190_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf140 = buf139; del buf139  # reuse
            buf141 = buf140; del buf140  # reuse
            # Topologically Sorted Source Nodes: [input_89, input_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_44.run(buf141, arg187_1, arg188_1, arg189_1, arg190_1, 108000, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            assert_size_stride(arg191_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_90, input_91], Original ATen: [aten.silu, aten.convolution]
            buf142 = extern_kernels.convolution(buf141, arg191_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf142, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg191_1
            del buf141
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1, arg195_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf143 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_45.run(buf143, arg192_1, arg193_1, arg194_1, arg195_1, 108000, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            buf144 = buf130; del buf130  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_46.run(buf143, buf144, 960, 113, stream=raw_stream0)
            buf145 = reinterpret_tensor(buf135, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf135  # reuse
            buf146 = reinterpret_tensor(buf145, (1, 480, 1, 1), (480, 1, 1, 1), 0); del buf145  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_47.run(buf146, buf144, 480, 2, stream=raw_stream0)
            assert_size_stride(arg196_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93, scale_50, scale_51], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf147 = extern_kernels.convolution(buf146, arg196_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf147, (1, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg196_1
            del buf146
            assert_size_stride(arg197_1, (20, ), (1, ), 'input')
            buf148 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50, scale_51, scale_52], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_48.run(buf148, arg197_1, 20, stream=raw_stream0)
            del arg197_1
            assert_size_stride(arg198_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93, scale_50, scale_51, scale_52, scale_53], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf149 = extern_kernels.convolution(buf148, arg198_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf149, (1, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg198_1
            del buf148
            assert_size_stride(arg199_1, (480, ), (1, ), 'input')
            buf150 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50, scale_51, scale_52, scale_53, scale_54, input_94], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_49.run(buf150, buf149, arg199_1, 108000, stream=raw_stream0)
            del arg199_1
            assert_size_stride(arg200_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93, scale_50, scale_51, scale_52, scale_53, scale_54, input_94, input_95], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf151 = extern_kernels.convolution(buf150, arg200_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf151, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg200_1
            del buf150
            assert_size_stride_grouped((arg201_1, arg202_1, arg203_1, arg204_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf152 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [input_96, result_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_50.run(buf152, arg201_1, arg202_1, arg203_1, arg204_1, buf138, 18000, stream=raw_stream0)
            del arg201_1
            del arg202_1
            del arg203_1
            del arg204_1
            del buf138
            assert_size_stride(arg205_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten.convolution]
            buf153 = extern_kernels.convolution(buf152, arg205_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf153, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg205_1
            assert_size_stride_grouped((arg206_1, arg207_1, arg208_1, arg209_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf154 = buf153; del buf153  # reuse
            buf155 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [input_98, input_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_44.run(buf155, arg206_1, arg207_1, arg208_1, arg209_1, 108000, stream=raw_stream0)
            del arg206_1
            del arg207_1
            del arg208_1
            del arg209_1
            assert_size_stride(arg210_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_99, input_100], Original ATen: [aten.silu, aten.convolution]
            buf156 = extern_kernels.convolution(buf155, arg210_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf156, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg210_1
            del buf155
            assert_size_stride_grouped((arg211_1, arg212_1, arg213_1, arg214_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf157 = buf156; del buf156  # reuse
            # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_45.run(buf157, arg211_1, arg212_1, arg213_1, arg214_1, 108000, stream=raw_stream0)
            del arg211_1
            del arg212_1
            del arg213_1
            del arg214_1
            buf158 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_46.run(buf157, buf158, 960, 113, stream=raw_stream0)
            buf159 = reinterpret_tensor(buf149, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf149  # reuse
            buf160 = reinterpret_tensor(buf159, (1, 480, 1, 1), (480, 1, 1, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_47.run(buf160, buf158, 480, 2, stream=raw_stream0)
            assert_size_stride(arg215_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102, scale_55, scale_56], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf161 = extern_kernels.convolution(buf160, arg215_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf161, (1, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg215_1
            del buf160
            assert_size_stride(arg216_1, (20, ), (1, ), 'input')
            buf162 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55, scale_56, scale_57], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_48.run(buf162, arg216_1, 20, stream=raw_stream0)
            del arg216_1
            assert_size_stride(arg217_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102, scale_55, scale_56, scale_57, scale_58], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf163 = extern_kernels.convolution(buf162, arg217_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf163, (1, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg217_1
            del buf162
            assert_size_stride(arg218_1, (480, ), (1, ), 'input')
            buf164 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55, scale_56, scale_57, scale_58, scale_59, input_103], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_49.run(buf164, buf163, arg218_1, 108000, stream=raw_stream0)
            del arg218_1
            assert_size_stride(arg219_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102, scale_55, scale_56, scale_57, scale_58, scale_59, input_103, input_104], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf165 = extern_kernels.convolution(buf164, arg219_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf165, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg219_1
            del buf164
            assert_size_stride_grouped((arg220_1, arg221_1, arg222_1, arg223_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf166 = buf165; del buf165  # reuse
            # Topologically Sorted Source Nodes: [input_105, result_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_50.run(buf166, arg220_1, arg221_1, arg222_1, arg223_1, buf152, 18000, stream=raw_stream0)
            del arg220_1
            del arg221_1
            del arg222_1
            del arg223_1
            del buf152
            assert_size_stride(arg224_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, result_7, input_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf167 = extern_kernels.convolution(buf166, arg224_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf167, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg224_1
            del buf166
            assert_size_stride_grouped((arg225_1, arg226_1, arg227_1, arg228_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf168 = buf167; del buf167  # reuse
            buf169 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [input_107, input_108], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_44.run(buf169, arg225_1, arg226_1, arg227_1, arg228_1, 108000, stream=raw_stream0)
            del arg225_1
            del arg226_1
            del arg227_1
            del arg228_1
            assert_size_stride(arg229_1, (480, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_108, input_109], Original ATen: [aten.silu, aten.convolution]
            buf170 = extern_kernels.convolution(buf169, arg229_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf170, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg229_1
            del buf169
            assert_size_stride_grouped((arg230_1, arg231_1, arg232_1, arg233_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf171 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_45.run(buf171, arg230_1, arg231_1, arg232_1, arg233_1, 108000, stream=raw_stream0)
            del arg230_1
            del arg231_1
            del arg232_1
            del arg233_1
            buf172 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_46.run(buf171, buf172, 960, 113, stream=raw_stream0)
            buf173 = reinterpret_tensor(buf163, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf163  # reuse
            buf174 = reinterpret_tensor(buf173, (1, 480, 1, 1), (480, 1, 1, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_47.run(buf174, buf172, 480, 2, stream=raw_stream0)
            del buf172
            assert_size_stride(arg234_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111, scale_60, scale_61], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf175 = extern_kernels.convolution(buf174, arg234_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf175, (1, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg234_1
            del buf174
            assert_size_stride(arg235_1, (20, ), (1, ), 'input')
            buf176 = buf175; del buf175  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60, scale_61, scale_62], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_48.run(buf176, arg235_1, 20, stream=raw_stream0)
            del arg235_1
            assert_size_stride(arg236_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111, scale_60, scale_61, scale_62, scale_63], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf177 = extern_kernels.convolution(buf176, arg236_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf177, (1, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg236_1
            del buf176
            assert_size_stride(arg237_1, (480, ), (1, ), 'input')
            buf178 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60, scale_61, scale_62, scale_63, scale_64, input_112], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_49.run(buf178, buf177, arg237_1, 108000, stream=raw_stream0)
            del arg237_1
            del buf177
            assert_size_stride(arg238_1, (112, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111, scale_60, scale_61, scale_62, scale_63, scale_64, input_112, input_113], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf179 = extern_kernels.convolution(buf178, arg238_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf179, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg238_1
            del buf178
            assert_size_stride_grouped((arg239_1, arg240_1, arg241_1, arg242_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf180 = buf179; del buf179  # reuse
            # Topologically Sorted Source Nodes: [input_114], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_51.run(buf180, arg239_1, arg240_1, arg241_1, arg242_1, 25200, stream=raw_stream0)
            del arg239_1
            del arg240_1
            del arg241_1
            del arg242_1
            assert_size_stride(arg243_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_115], Original ATen: [aten.convolution]
            buf181 = extern_kernels.convolution(buf180, arg243_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf181, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg243_1
            assert_size_stride_grouped((arg244_1, arg245_1, arg246_1, arg247_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf182 = buf181; del buf181  # reuse
            buf183 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [input_116, input_117], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf183, arg244_1, arg245_1, arg246_1, arg247_1, 151200, stream=raw_stream0)
            del arg244_1
            del arg245_1
            del arg246_1
            del arg247_1
            assert_size_stride(arg248_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_117, input_118], Original ATen: [aten.silu, aten.convolution]
            buf184 = extern_kernels.convolution(buf183, arg248_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf184, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg248_1
            del buf183
            assert_size_stride_grouped((arg249_1, arg250_1, arg251_1, arg252_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf185 = buf184; del buf184  # reuse
            # Topologically Sorted Source Nodes: [input_119], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf185, arg249_1, arg250_1, arg251_1, arg252_1, 151200, stream=raw_stream0)
            del arg249_1
            del arg250_1
            del arg251_1
            del arg252_1
            buf186 = empty_strided_cuda((1, 672, 1, 1, 2), (1344, 1, 1344, 1344, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf185, buf186, 1344, 113, stream=raw_stream0)
            buf187 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            buf188 = reinterpret_tensor(buf187, (1, 672, 1, 1), (672, 1, 1, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf188, buf186, 672, 2, stream=raw_stream0)
            assert_size_stride(arg253_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120, scale_65, scale_66], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf189 = extern_kernels.convolution(buf188, arg253_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf189, (1, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg253_1
            del buf188
            assert_size_stride(arg254_1, (28, ), (1, ), 'input')
            buf190 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_56.run(buf190, arg254_1, 28, stream=raw_stream0)
            del arg254_1
            assert_size_stride(arg255_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67, scale_68], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf191 = extern_kernels.convolution(buf190, arg255_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf191, (1, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg255_1
            del buf190
            assert_size_stride(arg256_1, (672, ), (1, ), 'input')
            buf192 = buf185; del buf185  # reuse
            # Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67, scale_68, scale_69, input_121], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_57.run(buf192, buf191, arg256_1, 151200, stream=raw_stream0)
            del arg256_1
            assert_size_stride(arg257_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120, scale_65, scale_66, scale_67, scale_68, scale_69, input_121, input_122], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf193 = extern_kernels.convolution(buf192, arg257_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf193, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg257_1
            del buf192
            assert_size_stride_grouped((arg258_1, arg259_1, arg260_1, arg261_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf194 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [input_123, result_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_58.run(buf194, arg258_1, arg259_1, arg260_1, arg261_1, buf180, 25200, stream=raw_stream0)
            del arg258_1
            del arg259_1
            del arg260_1
            del arg261_1
            del buf180
            assert_size_stride(arg262_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_124], Original ATen: [aten.convolution]
            buf195 = extern_kernels.convolution(buf194, arg262_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf195, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg262_1
            assert_size_stride_grouped((arg263_1, arg264_1, arg265_1, arg266_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf196 = buf195; del buf195  # reuse
            buf197 = buf196; del buf196  # reuse
            # Topologically Sorted Source Nodes: [input_125, input_126], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf197, arg263_1, arg264_1, arg265_1, arg266_1, 151200, stream=raw_stream0)
            del arg263_1
            del arg264_1
            del arg265_1
            del arg266_1
            assert_size_stride(arg267_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_126, input_127], Original ATen: [aten.silu, aten.convolution]
            buf198 = extern_kernels.convolution(buf197, arg267_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf198, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg267_1
            del buf197
            assert_size_stride_grouped((arg268_1, arg269_1, arg270_1, arg271_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf199 = buf198; del buf198  # reuse
            # Topologically Sorted Source Nodes: [input_128], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf199, arg268_1, arg269_1, arg270_1, arg271_1, 151200, stream=raw_stream0)
            del arg268_1
            del arg269_1
            del arg270_1
            del arg271_1
            buf200 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf199, buf200, 1344, 113, stream=raw_stream0)
            buf201 = reinterpret_tensor(buf191, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf191  # reuse
            buf202 = reinterpret_tensor(buf201, (1, 672, 1, 1), (672, 1, 1, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf202, buf200, 672, 2, stream=raw_stream0)
            assert_size_stride(arg272_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129, scale_70, scale_71], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf203 = extern_kernels.convolution(buf202, arg272_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf203, (1, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg272_1
            del buf202
            assert_size_stride(arg273_1, (28, ), (1, ), 'input')
            buf204 = buf203; del buf203  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70, scale_71, scale_72], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_56.run(buf204, arg273_1, 28, stream=raw_stream0)
            del arg273_1
            assert_size_stride(arg274_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129, scale_70, scale_71, scale_72, scale_73], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf205 = extern_kernels.convolution(buf204, arg274_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf205, (1, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg274_1
            del buf204
            assert_size_stride(arg275_1, (672, ), (1, ), 'input')
            buf206 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70, scale_71, scale_72, scale_73, scale_74, input_130], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_57.run(buf206, buf205, arg275_1, 151200, stream=raw_stream0)
            del arg275_1
            assert_size_stride(arg276_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129, scale_70, scale_71, scale_72, scale_73, scale_74, input_130, input_131], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf207 = extern_kernels.convolution(buf206, arg276_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf207, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg276_1
            del buf206
            assert_size_stride_grouped((arg277_1, arg278_1, arg279_1, arg280_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf208 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [input_132, result_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_58.run(buf208, arg277_1, arg278_1, arg279_1, arg280_1, buf194, 25200, stream=raw_stream0)
            del arg277_1
            del arg278_1
            del arg279_1
            del arg280_1
            del buf194
            assert_size_stride(arg281_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_133], Original ATen: [aten.convolution]
            buf209 = extern_kernels.convolution(buf208, arg281_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf209, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg281_1
            assert_size_stride_grouped((arg282_1, arg283_1, arg284_1, arg285_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf210 = buf209; del buf209  # reuse
            buf211 = buf210; del buf210  # reuse
            # Topologically Sorted Source Nodes: [input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf211, arg282_1, arg283_1, arg284_1, arg285_1, 151200, stream=raw_stream0)
            del arg282_1
            del arg283_1
            del arg284_1
            del arg285_1
            assert_size_stride(arg286_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_135, input_136], Original ATen: [aten.silu, aten.convolution]
            buf212 = extern_kernels.convolution(buf211, arg286_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf212, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg286_1
            del buf211
            assert_size_stride_grouped((arg287_1, arg288_1, arg289_1, arg290_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf213 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [input_137], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf213, arg287_1, arg288_1, arg289_1, arg290_1, 151200, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg290_1
            buf214 = buf200; del buf200  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf213, buf214, 1344, 113, stream=raw_stream0)
            buf215 = reinterpret_tensor(buf205, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf205  # reuse
            buf216 = reinterpret_tensor(buf215, (1, 672, 1, 1), (672, 1, 1, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf216, buf214, 672, 2, stream=raw_stream0)
            del buf214
            assert_size_stride(arg291_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138, scale_75, scale_76], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf217 = extern_kernels.convolution(buf216, arg291_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf217, (1, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg291_1
            del buf216
            assert_size_stride(arg292_1, (28, ), (1, ), 'input')
            buf218 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75, scale_76, scale_77], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_56.run(buf218, arg292_1, 28, stream=raw_stream0)
            del arg292_1
            assert_size_stride(arg293_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138, scale_75, scale_76, scale_77, scale_78], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf219 = extern_kernels.convolution(buf218, arg293_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf219, (1, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg293_1
            del buf218
            assert_size_stride(arg294_1, (672, ), (1, ), 'input')
            buf220 = buf213; del buf213  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75, scale_76, scale_77, scale_78, scale_79, input_139], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_57.run(buf220, buf219, arg294_1, 151200, stream=raw_stream0)
            del arg294_1
            assert_size_stride(arg295_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138, scale_75, scale_76, scale_77, scale_78, scale_79, input_139, input_140], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf221 = extern_kernels.convolution(buf220, arg295_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf221, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg295_1
            del buf220
            assert_size_stride_grouped((arg296_1, arg297_1, arg298_1, arg299_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf222 = buf221; del buf221  # reuse
            # Topologically Sorted Source Nodes: [input_141, result_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_58.run(buf222, arg296_1, arg297_1, arg298_1, arg299_1, buf208, 25200, stream=raw_stream0)
            del arg296_1
            del arg297_1
            del arg298_1
            del arg299_1
            del buf208
            assert_size_stride(arg300_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141, result_10, input_142], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf223 = extern_kernels.convolution(buf222, arg300_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf223, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg300_1
            del buf222
            assert_size_stride_grouped((arg301_1, arg302_1, arg303_1, arg304_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf224 = buf223; del buf223  # reuse
            buf225 = buf224; del buf224  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf225, arg301_1, arg302_1, arg303_1, arg304_1, 151200, stream=raw_stream0)
            del arg301_1
            del arg302_1
            del arg303_1
            del arg304_1
            assert_size_stride(arg305_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_144, input_145], Original ATen: [aten.silu, aten.convolution]
            buf226 = extern_kernels.convolution(buf225, arg305_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf226, (1, 672, 8, 8), (43008, 1, 5376, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg305_1
            del buf225
            assert_size_stride_grouped((arg306_1, arg307_1, arg308_1, arg309_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf227 = buf226; del buf226  # reuse
            buf228 = reinterpret_tensor(buf219, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf219  # reuse
            buf229 = reinterpret_tensor(buf228, (1, 672, 1, 1), (672, 1, 1, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147, scale_80], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59.run(buf227, buf229, arg306_1, arg307_1, arg308_1, arg309_1, 672, 64, stream=raw_stream0)
            del arg306_1
            del arg307_1
            del arg308_1
            del arg309_1
            assert_size_stride(arg310_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147, scale_80, scale_81], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf230 = extern_kernels.convolution(buf229, arg310_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf230, (1, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg310_1
            del buf229
            assert_size_stride(arg311_1, (28, ), (1, ), 'input')
            buf231 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [input_147, scale_80, scale_81, scale_82], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_56.run(buf231, arg311_1, 28, stream=raw_stream0)
            del arg311_1
            assert_size_stride(arg312_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147, scale_80, scale_81, scale_82, scale_83], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf232 = extern_kernels.convolution(buf231, arg312_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf232, (1, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg312_1
            del buf231
            assert_size_stride(arg313_1, (672, ), (1, ), 'input')
            buf233 = buf227; del buf227  # reuse
            # Topologically Sorted Source Nodes: [input_147, scale_80, scale_81, scale_82, scale_83, scale_84, input_148], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_60.run(buf233, buf232, arg313_1, 43008, stream=raw_stream0)
            del arg313_1
            del buf232
            assert_size_stride(arg314_1, (192, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147, scale_80, scale_81, scale_82, scale_83, scale_84, input_148, input_149], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf234 = extern_kernels.convolution(buf233, arg314_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf234, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg314_1
            del buf233
            assert_size_stride_grouped((arg315_1, arg316_1, arg317_1, arg318_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf235 = buf234; del buf234  # reuse
            # Topologically Sorted Source Nodes: [input_150], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_61.run(buf235, arg315_1, arg316_1, arg317_1, arg318_1, 12288, stream=raw_stream0)
            del arg315_1
            del arg316_1
            del arg317_1
            del arg318_1
            assert_size_stride(arg319_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_151], Original ATen: [aten.convolution]
            buf236 = extern_kernels.convolution(buf235, arg319_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf236, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg319_1
            assert_size_stride_grouped((arg320_1, arg321_1, arg322_1, arg323_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf237 = buf236; del buf236  # reuse
            buf238 = buf237; del buf237  # reuse
            # Topologically Sorted Source Nodes: [input_152, input_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_62.run(buf238, arg320_1, arg321_1, arg322_1, arg323_1, 73728, stream=raw_stream0)
            del arg320_1
            del arg321_1
            del arg322_1
            del arg323_1
            assert_size_stride(arg324_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_153, input_154], Original ATen: [aten.silu, aten.convolution]
            buf239 = extern_kernels.convolution(buf238, arg324_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf239, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg324_1
            del buf238
            assert_size_stride_grouped((arg325_1, arg326_1, arg327_1, arg328_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf240 = buf239; del buf239  # reuse
            buf241 = reinterpret_tensor(buf74, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf74  # reuse
            buf242 = reinterpret_tensor(buf241, (1, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf241  # reuse
            # Topologically Sorted Source Nodes: [input_155, input_156, scale_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63.run(buf240, buf242, arg325_1, arg326_1, arg327_1, arg328_1, 1152, 64, stream=raw_stream0)
            del arg325_1
            del arg326_1
            del arg327_1
            del arg328_1
            assert_size_stride(arg329_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156, scale_85, scale_86], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf243 = extern_kernels.convolution(buf242, arg329_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf243, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg329_1
            del buf242
            assert_size_stride(arg330_1, (48, ), (1, ), 'input')
            buf244 = buf243; del buf243  # reuse
            # Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_64.run(buf244, arg330_1, 48, stream=raw_stream0)
            del arg330_1
            assert_size_stride(arg331_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87, scale_88], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf245 = extern_kernels.convolution(buf244, arg331_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf245, (1, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg331_1
            del buf244
            assert_size_stride(arg332_1, (1152, ), (1, ), 'input')
            buf246 = buf240; del buf240  # reuse
            # Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87, scale_88, scale_89, input_157], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_65.run(buf246, buf245, arg332_1, 73728, stream=raw_stream0)
            del arg332_1
            assert_size_stride(arg333_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156, scale_85, scale_86, scale_87, scale_88, scale_89, input_157, input_158], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf247 = extern_kernels.convolution(buf246, arg333_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf247, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg333_1
            del buf246
            assert_size_stride_grouped((arg334_1, arg335_1, arg336_1, arg337_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf248 = buf247; del buf247  # reuse
            # Topologically Sorted Source Nodes: [input_159, result_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_66.run(buf248, arg334_1, arg335_1, arg336_1, arg337_1, buf235, 12288, stream=raw_stream0)
            del arg334_1
            del arg335_1
            del arg336_1
            del arg337_1
            del buf235
            assert_size_stride(arg338_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_160], Original ATen: [aten.convolution]
            buf249 = extern_kernels.convolution(buf248, arg338_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf249, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg338_1
            assert_size_stride_grouped((arg339_1, arg340_1, arg341_1, arg342_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf250 = buf249; del buf249  # reuse
            buf251 = buf250; del buf250  # reuse
            # Topologically Sorted Source Nodes: [input_161, input_162], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_62.run(buf251, arg339_1, arg340_1, arg341_1, arg342_1, 73728, stream=raw_stream0)
            del arg339_1
            del arg340_1
            del arg341_1
            del arg342_1
            assert_size_stride(arg343_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_162, input_163], Original ATen: [aten.silu, aten.convolution]
            buf252 = extern_kernels.convolution(buf251, arg343_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf252, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg343_1
            del buf251
            assert_size_stride_grouped((arg344_1, arg345_1, arg346_1, arg347_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf253 = buf252; del buf252  # reuse
            buf254 = reinterpret_tensor(buf245, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf245  # reuse
            buf255 = reinterpret_tensor(buf254, (1, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf254  # reuse
            # Topologically Sorted Source Nodes: [input_164, input_165, scale_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63.run(buf253, buf255, arg344_1, arg345_1, arg346_1, arg347_1, 1152, 64, stream=raw_stream0)
            del arg344_1
            del arg345_1
            del arg346_1
            del arg347_1
            assert_size_stride(arg348_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_165, scale_90, scale_91], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf256 = extern_kernels.convolution(buf255, arg348_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf256, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg348_1
            del buf255
            assert_size_stride(arg349_1, (48, ), (1, ), 'input')
            buf257 = buf256; del buf256  # reuse
            # Topologically Sorted Source Nodes: [input_165, scale_90, scale_91, scale_92], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_64.run(buf257, arg349_1, 48, stream=raw_stream0)
            del arg349_1
            assert_size_stride(arg350_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_165, scale_90, scale_91, scale_92, scale_93], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf258 = extern_kernels.convolution(buf257, arg350_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf258, (1, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg350_1
            del buf257
            assert_size_stride(arg351_1, (1152, ), (1, ), 'input')
            buf259 = buf253; del buf253  # reuse
            # Topologically Sorted Source Nodes: [input_165, scale_90, scale_91, scale_92, scale_93, scale_94, input_166], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_65.run(buf259, buf258, arg351_1, 73728, stream=raw_stream0)
            del arg351_1
            assert_size_stride(arg352_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_165, scale_90, scale_91, scale_92, scale_93, scale_94, input_166, input_167], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf260 = extern_kernels.convolution(buf259, arg352_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf260, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg352_1
            del buf259
            assert_size_stride_grouped((arg353_1, arg354_1, arg355_1, arg356_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf261 = buf260; del buf260  # reuse
            # Topologically Sorted Source Nodes: [input_168, result_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_66.run(buf261, arg353_1, arg354_1, arg355_1, arg356_1, buf248, 12288, stream=raw_stream0)
            del arg353_1
            del arg354_1
            del arg355_1
            del arg356_1
            del buf248
            assert_size_stride(arg357_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_169], Original ATen: [aten.convolution]
            buf262 = extern_kernels.convolution(buf261, arg357_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf262, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg357_1
            assert_size_stride_grouped((arg358_1, arg359_1, arg360_1, arg361_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf263 = buf262; del buf262  # reuse
            buf264 = buf263; del buf263  # reuse
            # Topologically Sorted Source Nodes: [input_170, input_171], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_62.run(buf264, arg358_1, arg359_1, arg360_1, arg361_1, 73728, stream=raw_stream0)
            del arg358_1
            del arg359_1
            del arg360_1
            del arg361_1
            assert_size_stride(arg362_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_171, input_172], Original ATen: [aten.silu, aten.convolution]
            buf265 = extern_kernels.convolution(buf264, arg362_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf265, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg362_1
            del buf264
            assert_size_stride_grouped((arg363_1, arg364_1, arg365_1, arg366_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf266 = buf265; del buf265  # reuse
            buf267 = reinterpret_tensor(buf258, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf258  # reuse
            buf268 = reinterpret_tensor(buf267, (1, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [input_173, input_174, scale_95], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63.run(buf266, buf268, arg363_1, arg364_1, arg365_1, arg366_1, 1152, 64, stream=raw_stream0)
            del arg363_1
            del arg364_1
            del arg365_1
            del arg366_1
            assert_size_stride(arg367_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_174, scale_95, scale_96], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf269 = extern_kernels.convolution(buf268, arg367_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf269, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg367_1
            del buf268
            assert_size_stride(arg368_1, (48, ), (1, ), 'input')
            buf270 = buf269; del buf269  # reuse
            # Topologically Sorted Source Nodes: [input_174, scale_95, scale_96, scale_97], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_64.run(buf270, arg368_1, 48, stream=raw_stream0)
            del arg368_1
            assert_size_stride(arg369_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_174, scale_95, scale_96, scale_97, scale_98], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf271 = extern_kernels.convolution(buf270, arg369_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf271, (1, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg369_1
            del buf270
            assert_size_stride(arg370_1, (1152, ), (1, ), 'input')
            buf272 = buf266; del buf266  # reuse
            # Topologically Sorted Source Nodes: [input_174, scale_95, scale_96, scale_97, scale_98, scale_99, input_175], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_65.run(buf272, buf271, arg370_1, 73728, stream=raw_stream0)
            del arg370_1
            assert_size_stride(arg371_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_174, scale_95, scale_96, scale_97, scale_98, scale_99, input_175, input_176], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf273 = extern_kernels.convolution(buf272, arg371_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf273, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg371_1
            del buf272
            assert_size_stride_grouped((arg372_1, arg373_1, arg374_1, arg375_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf274 = buf273; del buf273  # reuse
            # Topologically Sorted Source Nodes: [input_177, result_13], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_66.run(buf274, arg372_1, arg373_1, arg374_1, arg375_1, buf261, 12288, stream=raw_stream0)
            del arg372_1
            del arg373_1
            del arg374_1
            del arg375_1
            del buf261
            assert_size_stride(arg376_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_178], Original ATen: [aten.convolution]
            buf275 = extern_kernels.convolution(buf274, arg376_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf275, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg376_1
            assert_size_stride_grouped((arg377_1, arg378_1, arg379_1, arg380_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf276 = buf275; del buf275  # reuse
            buf277 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [input_179, input_180], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_62.run(buf277, arg377_1, arg378_1, arg379_1, arg380_1, 73728, stream=raw_stream0)
            del arg377_1
            del arg378_1
            del arg379_1
            del arg380_1
            assert_size_stride(arg381_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_180, input_181], Original ATen: [aten.silu, aten.convolution]
            buf278 = extern_kernels.convolution(buf277, arg381_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf278, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg381_1
            del buf277
            assert_size_stride_grouped((arg382_1, arg383_1, arg384_1, arg385_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf279 = buf278; del buf278  # reuse
            buf280 = reinterpret_tensor(buf271, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf271  # reuse
            buf281 = reinterpret_tensor(buf280, (1, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf280  # reuse
            # Topologically Sorted Source Nodes: [input_182, input_183, scale_100], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63.run(buf279, buf281, arg382_1, arg383_1, arg384_1, arg385_1, 1152, 64, stream=raw_stream0)
            del arg382_1
            del arg383_1
            del arg384_1
            del arg385_1
            assert_size_stride(arg386_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_183, scale_100, scale_101], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf282 = extern_kernels.convolution(buf281, arg386_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf282, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg386_1
            del buf281
            assert_size_stride(arg387_1, (48, ), (1, ), 'input')
            buf283 = buf282; del buf282  # reuse
            # Topologically Sorted Source Nodes: [input_183, scale_100, scale_101, scale_102], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_64.run(buf283, arg387_1, 48, stream=raw_stream0)
            del arg387_1
            assert_size_stride(arg388_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_183, scale_100, scale_101, scale_102, scale_103], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf284 = extern_kernels.convolution(buf283, arg388_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf284, (1, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg388_1
            del buf283
            assert_size_stride(arg389_1, (1152, ), (1, ), 'input')
            buf285 = buf279; del buf279  # reuse
            # Topologically Sorted Source Nodes: [input_183, scale_100, scale_101, scale_102, scale_103, scale_104, input_184], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_65.run(buf285, buf284, arg389_1, 73728, stream=raw_stream0)
            del arg389_1
            assert_size_stride(arg390_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_183, scale_100, scale_101, scale_102, scale_103, scale_104, input_184, input_185], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf286 = extern_kernels.convolution(buf285, arg390_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf286, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg390_1
            del buf285
            assert_size_stride_grouped((arg391_1, arg392_1, arg393_1, arg394_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf287 = buf286; del buf286  # reuse
            # Topologically Sorted Source Nodes: [input_186, result_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_66.run(buf287, arg391_1, arg392_1, arg393_1, arg394_1, buf274, 12288, stream=raw_stream0)
            del arg391_1
            del arg392_1
            del arg393_1
            del arg394_1
            del buf274
            assert_size_stride(arg395_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_186, result_14, input_187], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf288 = extern_kernels.convolution(buf287, arg395_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf288, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg395_1
            del buf287
            assert_size_stride_grouped((arg396_1, arg397_1, arg398_1, arg399_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf289 = buf288; del buf288  # reuse
            buf290 = buf289; del buf289  # reuse
            # Topologically Sorted Source Nodes: [input_188, input_189], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_62.run(buf290, arg396_1, arg397_1, arg398_1, arg399_1, 73728, stream=raw_stream0)
            del arg396_1
            del arg397_1
            del arg398_1
            del arg399_1
            assert_size_stride(arg400_1, (1152, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_189, input_190], Original ATen: [aten.silu, aten.convolution]
            buf291 = extern_kernels.convolution(buf290, arg400_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf291, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg400_1
            del buf290
            assert_size_stride_grouped((arg401_1, arg402_1, arg403_1, arg404_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf292 = buf291; del buf291  # reuse
            buf293 = reinterpret_tensor(buf284, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf284  # reuse
            buf294 = reinterpret_tensor(buf293, (1, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf293  # reuse
            # Topologically Sorted Source Nodes: [input_191, input_192, scale_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_63.run(buf292, buf294, arg401_1, arg402_1, arg403_1, arg404_1, 1152, 64, stream=raw_stream0)
            del arg401_1
            del arg402_1
            del arg403_1
            del arg404_1
            assert_size_stride(arg405_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_192, scale_105, scale_106], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf295 = extern_kernels.convolution(buf294, arg405_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf295, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg405_1
            del buf294
            assert_size_stride(arg406_1, (48, ), (1, ), 'input')
            buf296 = buf295; del buf295  # reuse
            # Topologically Sorted Source Nodes: [input_192, scale_105, scale_106, scale_107], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_64.run(buf296, arg406_1, 48, stream=raw_stream0)
            del arg406_1
            assert_size_stride(arg407_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_192, scale_105, scale_106, scale_107, scale_108], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf297 = extern_kernels.convolution(buf296, arg407_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf297, (1, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg407_1
            del buf296
            assert_size_stride(arg408_1, (1152, ), (1, ), 'input')
            buf298 = buf292; del buf292  # reuse
            # Topologically Sorted Source Nodes: [input_192, scale_105, scale_106, scale_107, scale_108, scale_109, input_193], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_65.run(buf298, buf297, arg408_1, 73728, stream=raw_stream0)
            del arg408_1
            del buf297
            assert_size_stride(arg409_1, (320, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_192, scale_105, scale_106, scale_107, scale_108, scale_109, input_193, input_194], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf299 = extern_kernels.convolution(buf298, arg409_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf299, (1, 320, 8, 8), (20480, 1, 2560, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg409_1
            del buf298
            assert_size_stride_grouped((arg410_1, arg411_1, arg412_1, arg413_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf300 = buf299; del buf299  # reuse
            # Topologically Sorted Source Nodes: [input_195], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_67.run(buf300, arg410_1, arg411_1, arg412_1, arg413_1, 20480, stream=raw_stream0)
            del arg410_1
            del arg411_1
            del arg412_1
            del arg413_1
            assert_size_stride(arg414_1, (1920, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_196], Original ATen: [aten.convolution]
            buf301 = extern_kernels.convolution(buf300, arg414_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf301, (1, 1920, 8, 8), (122880, 1, 15360, 1920), torch.float32, 'torch.ops.aten.convolution.default')
            del arg414_1
            assert_size_stride_grouped((arg415_1, arg416_1, arg417_1, arg418_1), ((1920, ), (1920, ), (1920, ), (1920, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf302 = buf301; del buf301  # reuse
            buf303 = buf302; del buf302  # reuse
            # Topologically Sorted Source Nodes: [input_197, input_198], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_68.run(buf303, arg415_1, arg416_1, arg417_1, arg418_1, 122880, stream=raw_stream0)
            del arg415_1
            del arg416_1
            del arg417_1
            del arg418_1
            assert_size_stride(arg419_1, (1920, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_198, input_199], Original ATen: [aten.silu, aten.convolution]
            buf304 = extern_kernels.convolution(buf303, arg419_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1920, bias=None)
            assert_tensor_metadata(buf304, (1, 1920, 8, 8), (122880, 1, 15360, 1920), torch.float32, 'torch.ops.aten.convolution.default')
            del arg419_1
            del buf303
            assert_size_stride_grouped((arg420_1, arg421_1, arg422_1, arg423_1), ((1920, ), (1920, ), (1920, ), (1920, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf305 = buf304; del buf304  # reuse
            buf306 = reinterpret_tensor(buf102, (1, 1920, 1, 1), (1920, 1, 1920, 1920), 0); del buf102  # reuse
            buf307 = reinterpret_tensor(buf306, (1, 1920, 1, 1), (1920, 1, 1, 1), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [input_200, input_201, scale_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69.run(buf305, buf307, arg420_1, arg421_1, arg422_1, arg423_1, 1920, 64, stream=raw_stream0)
            del arg420_1
            del arg421_1
            del arg422_1
            del arg423_1
            assert_size_stride(arg424_1, (80, 1920, 1, 1), (1920, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_201, scale_110, scale_111], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf308 = extern_kernels.convolution(buf307, arg424_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf308, (1, 80, 1, 1), (80, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg424_1
            del buf307
            assert_size_stride(arg425_1, (80, ), (1, ), 'input')
            buf309 = buf308; del buf308  # reuse
            # Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_70.run(buf309, arg425_1, 80, stream=raw_stream0)
            del arg425_1
            assert_size_stride(arg426_1, (1920, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112, scale_113], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf310 = extern_kernels.convolution(buf309, arg426_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf310, (1, 1920, 1, 1), (1920, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg426_1
            del buf309
            assert_size_stride(arg427_1, (1920, ), (1, ), 'input')
            buf311 = buf305; del buf305  # reuse
            # Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112, scale_113, scale_114, input_202], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_71.run(buf311, buf310, arg427_1, 122880, stream=raw_stream0)
            del arg427_1
            del buf310
            assert_size_stride(arg428_1, (320, 1920, 1, 1), (1920, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_201, scale_110, scale_111, scale_112, scale_113, scale_114, input_202, input_203], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf312 = extern_kernels.convolution(buf311, arg428_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf312, (1, 320, 8, 8), (20480, 1, 2560, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg428_1
            del buf311
            assert_size_stride_grouped((arg429_1, arg430_1, arg431_1, arg432_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf313 = buf312; del buf312  # reuse
            # Topologically Sorted Source Nodes: [input_204, result_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_72.run(buf313, arg429_1, arg430_1, arg431_1, arg432_1, buf300, 20480, stream=raw_stream0)
            del arg429_1
            del arg430_1
            del arg431_1
            del arg432_1
            del buf300
            assert_size_stride(arg433_1, (1280, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_204, result_15, input_205], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf314 = extern_kernels.convolution(buf313, arg433_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf314, (1, 1280, 8, 8), (81920, 1, 10240, 1280), torch.float32, 'torch.ops.aten.convolution.default')
            del arg433_1
            del buf313
            assert_size_stride_grouped((arg434_1, arg435_1, arg436_1, arg437_1), ((1280, ), (1280, ), (1280, ), (1280, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf315 = buf314; del buf314  # reuse
            buf316 = empty_strided_cuda((1, 1280, 1, 1), (1280, 1, 1280, 1280), torch.float32)
            buf317 = buf316; del buf316  # reuse
            # Topologically Sorted Source Nodes: [input_206, input_207, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_73.run(buf315, buf317, arg434_1, arg435_1, arg436_1, arg437_1, 1280, 64, stream=raw_stream0)
            del arg434_1
            del arg435_1
            del arg436_1
            del arg437_1
            del buf315
            assert_size_stride_grouped((arg439_1, arg438_1), ((1000, ), (1000, 1280)), ((1, ), (1280, 1)), 'input')
            buf318 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_207, x, x_1, input_209], Original ATen: [aten.silu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg439_1, reinterpret_tensor(buf317, (1, 1280), (0, 1), 0), reinterpret_tensor(arg438_1, (1280, 1000), (1, 1280), 0), alpha=1, beta=1, out=buf318)
            del arg438_1
            del arg439_1
            del buf317
        return (buf318, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 240, 240), (172800, 57600, 240, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((32, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((8, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((32, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((16, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((16, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((4, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((16, 4, 1, 1), (4, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((16, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((96, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((4, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((96, 4, 1, 1), (4, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((24, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((144, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((144, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((6, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((6, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((144, 6, 1, 1), (6, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((24, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((144, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((144, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((6, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((6, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((144, 6, 1, 1), (6, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((24, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((144, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((144, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((6, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((6, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((144, 6, 1, 1), (6, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((40, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((240, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((10, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((10, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((240, 10, 1, 1), (10, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((40, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((240, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((10, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((10, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((240, 10, 1, 1), (10, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((40, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((10, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((10, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((240, 10, 1, 1), (10, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((80, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((80, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((80, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((480, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((112, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((192, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((1152, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((320, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((1920, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((1920, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((80, 1920, 1, 1), (1920, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((1920, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((1920, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((320, 1920, 1, 1), (1920, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((1280, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((1000, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

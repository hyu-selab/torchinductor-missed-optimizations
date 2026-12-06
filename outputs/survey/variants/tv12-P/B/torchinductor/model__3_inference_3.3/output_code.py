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


# kernel path: /workspace/work/survey/cache/g2/cg2t7ecetazgvqkzkhwspihxv4eme5lattt3uweldyeeod4fjys7.py
# Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
# Graph fragment:
#   %buf7 : Tensor "f32[1, 32, 1, 1, 113][3616, 1, 3616, 3616, 32]cuda:0" = PlaceHolder[target=buf7]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   return %buf8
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 14720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_5(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oo/coogruslsebgfksjhdbvsznrua6tllcirdwwluhu7oswrf57o6m2.py
# Topologically Sorted Source Nodes: [input_6, scale, v, getitem, flatten_1, mul, y], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_1 => view_1
#   getitem => unsqueeze_16
#   input_6 => add_5, div_1, exp_1, neg_1
#   mul => mul_4
#   scale => mean
#   v => view
#   y => sum_1
# Graph fragment:
#   %buf8 : Tensor "f32[1, 32, 1, 1][32, 1, 32, 32]cuda:0" = PlaceHolder[target=buf8]
#   %arg11_1 : Tensor "f32[8, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=arg11_1]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   %view : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [1, 32]), kwargs = {})
#   %unsqueeze_16 : Tensor "f32[1, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view, 1), kwargs = {})
#   %view_1 : Tensor "f32[8, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg11_1, [8, 32]), kwargs = {})
#   %mul_4 : Tensor "f32[1, 8, 32][256, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_16, %view_1), kwargs = {})
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_4, [-1]), kwargs = {})
#   return %sum_1
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_6 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 64, 'r0_': 1152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_6(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 14400.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2i/c2iml3phrmgdpg47mfjxwhh3uqepjc3k64lrttfvx7nue4ltjfwu.py
# Topologically Sorted Source Nodes: [y_1, scale_1, scale_2, mul_1, flatten_3, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_3 => view_4
#   mul_1 => mul_5, unsqueeze_25, unsqueeze_26, unsqueeze_27, view_5
#   scale_1 => unsqueeze_17, unsqueeze_18
#   scale_2 => add_7, div_2, exp_2, neg_2, squeeze, squeeze_1
#   y_1 => add_6
#   y_2 => sum_2
# Graph fragment:
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %arg12_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[32, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=arg13_1]
#   %add_6 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_1, %arg12_1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_6, 2), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_17, 3), kwargs = {})
#   %neg_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_18,), kwargs = {})
#   %exp_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_7 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_2, 1), kwargs = {})
#   %div_2 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_18, %add_7), kwargs = {})
#   %squeeze : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_2, 3), kwargs = {})
#   %squeeze_1 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze, 2), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_1, 2), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_25, 3), kwargs = {})
#   %view_5 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_26, [1, 8]), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[1, 1, 8][8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_5, 1), kwargs = {})
#   %view_4 : Tensor "f32[32, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg13_1, [32, 8]), kwargs = {})
#   %mul_5 : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_27, %view_4), kwargs = {})
#   %sum_2 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_5, [-1]), kwargs = {})
#   return %sum_2
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_7 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 1088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_7(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    tmp8 = tl.load(in_ptr2 + (r0_1 + 8*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lg/clgpqdpbvzlze2n2xte24fdokmfmj7ikmeoj3j7cg5lhtvkzxawr.py
# Topologically Sorted Source Nodes: [input_6, y_3, scale_3, scale_4, input_7], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   input_7 => mul_6
#   scale_3 => unsqueeze_28, unsqueeze_29
#   scale_4 => sigmoid
#   y_3 => add_8
# Graph fragment:
#   %sum_2 : Tensor "f32[1, 32][32, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %arg14_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %add_4 : Tensor "f32[1, 32, 120, 120][460800, 1, 3840, 32]cuda:0" = PlaceHolder[target=add_4]
#   %neg_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %add_8 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_2, %arg14_1), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_8, 2), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, 3), kwargs = {})
#   %sigmoid : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_29,), kwargs = {})
#   %mul_6 : Tensor "f32[1, 32, 120, 120][460800, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid, %div_1), kwargs = {})
#   return %mul_6
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_8 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5529856}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_8(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/dw/cdwgjc43hmbj43kanlqng7kgxsvsjiae5fxadvzdbvr2d4k5bjwo.py
# Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_9 => add_10, add_9, mul_7, mul_8, rsqrt_2, sub_2, unsqueeze_30, unsqueeze_31, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37
# Graph fragment:
#   %convolution_2 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=convolution_2]
#   %arg16_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %unsqueeze_30 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg16_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_31), kwargs = {})
#   %add_9 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg17_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_9,), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_33), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %add_10 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %unsqueeze_37), kwargs = {})
#   return %add_10
triton_poi_fused__native_batch_norm_legit_no_training_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2765056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/wi/cwik7nidl4lb5e7dj5q75sm3shtcwmvvj46pwz2ma27ggg2eogta.py
# Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_12 => add_13, div_3, exp_3, neg_3
#   scale_5 => mean_1
# Graph fragment:
#   %add_12 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_12]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_12,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_13 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_12, %add_13), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   return %buf16
triton_red_fused_mean_silu_10 = async_compile.triton('triton_red_fused_mean_silu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 936064, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_10(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/zj/czjfl3vgj5hwdj54i57pkudadvgqsf5yz2vu6246d36fm5vyqqae.py
# Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_12 => add_13, div_3, exp_3, neg_3
#   scale_5 => mean_1
# Graph fragment:
#   %buf16 : Tensor "f32[1, 16, 1, 1, 113][1808, 1, 1808, 1808, 16]cuda:0" = PlaceHolder[target=buf16]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_12,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_13 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_12, %add_13), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   return %buf17
triton_red_fused_mean_silu_11 = async_compile.triton('triton_red_fused_mean_silu_11', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 7360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_11(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iv/civmrjtiofbxnwpu75znw5zqiswpok5snlp7u4yk3uvioqxpdrfj.py
# Topologically Sorted Source Nodes: [input_12, scale_5, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_5 => view_7
#   getitem_4 => unsqueeze_46
#   input_12 => add_13, div_3, exp_3, neg_3
#   mul_3 => mul_11
#   scale_5 => mean_1
#   v_2 => view_6
#   y_4 => sum_3
# Graph fragment:
#   %buf17 : Tensor "f32[1, 16, 1, 1][16, 1, 16, 16]cuda:0" = PlaceHolder[target=buf17]
#   %arg25_1 : Tensor "f32[4, 16, 1, 1][16, 1, 1, 1]cuda:0" = PlaceHolder[target=arg25_1]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_12,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_13 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_12, %add_13), kwargs = {})
#   %mean_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_3, [-1, -2], True), kwargs = {})
#   %view_6 : Tensor "f32[1, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [1, 16]), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[1, 1, 16][16, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_6, 1), kwargs = {})
#   %view_7 : Tensor "f32[4, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg25_1, [4, 16]), kwargs = {})
#   %mul_11 : Tensor "f32[1, 4, 16][64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_46, %view_7), kwargs = {})
#   %sum_3 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_11, [-1]), kwargs = {})
#   return %sum_3
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_12 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 16, 'r0_': 320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_12(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
    r0_numel = 16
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 16*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 14400.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ob/cobmjua5jblv54kkms7k2iyampghelpzcgaea43xbn6ihi2xmlag.py
# Topologically Sorted Source Nodes: [y_5, scale_6, scale_7, mul_4, flatten_7, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_7 => view_10
#   mul_4 => mul_12, unsqueeze_55, unsqueeze_56, unsqueeze_57, view_11
#   scale_6 => unsqueeze_47, unsqueeze_48
#   scale_7 => add_15, div_4, exp_4, neg_4, squeeze_2, squeeze_3
#   y_5 => add_14
#   y_6 => sum_4
# Graph fragment:
#   %sum_3 : Tensor "f32[1, 4][4, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %arg26_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[16, 4, 1, 1][4, 1, 1, 1]cuda:0" = PlaceHolder[target=arg27_1]
#   %add_14 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_3, %arg26_1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_14, 2), kwargs = {})
#   %unsqueeze_48 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_47, 3), kwargs = {})
#   %neg_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_48,), kwargs = {})
#   %exp_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_15 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_48, %add_15), kwargs = {})
#   %squeeze_2 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_4, 3), kwargs = {})
#   %squeeze_3 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_2, 2), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_3, 2), kwargs = {})
#   %unsqueeze_56 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_55, 3), kwargs = {})
#   %view_11 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_56, [1, 4]), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[1, 1, 4][4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_11, 1), kwargs = {})
#   %view_10 : Tensor "f32[16, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg27_1, [16, 4]), kwargs = {})
#   %mul_12 : Tensor "f32[1, 16, 4][64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_57, %view_10), kwargs = {})
#   %sum_4 : Tensor "f32[1, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_12, [-1]), kwargs = {})
#   return %sum_4
triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_13 = async_compile.triton('triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_13(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (4*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr0 + (1))
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK])
    tmp14 = tl.load(in_ptr1 + (1))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp21 = tl.load(in_ptr2 + (1 + 4*x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (2))
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK])
    tmp26 = tl.load(in_ptr1 + (2))
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK])
    tmp33 = tl.load(in_ptr2 + (2 + 4*x0), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr0 + (3))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp38 = tl.load(in_ptr1 + (3))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp45 = tl.load(in_ptr2 + (3 + 4*x0), xmask, eviction_policy='evict_last')
    tmp4 = tmp1 + tmp3
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp16 = tmp13 + tmp15
    tmp17 = -tmp16
    tmp18 = libdevice.exp(tmp17)
    tmp19 = tmp18 + tmp7
    tmp20 = (tmp16 / tmp19)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp11 + tmp22
    tmp28 = tmp25 + tmp27
    tmp29 = -tmp28
    tmp30 = libdevice.exp(tmp29)
    tmp31 = tmp30 + tmp7
    tmp32 = (tmp28 / tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp23 + tmp34
    tmp40 = tmp37 + tmp39
    tmp41 = -tmp40
    tmp42 = libdevice.exp(tmp41)
    tmp43 = tmp42 + tmp7
    tmp44 = (tmp40 / tmp43)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp35 + tmp46
    tl.store(out_ptr0 + (x0), tmp47, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/62/c62n2vji54givoxp5ay5gkexct24s4bxftlehxhizrzojwd7iyw2.py
# Topologically Sorted Source Nodes: [input_12, y_7, scale_8, scale_9, input_13], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_12 => add_13, div_3, exp_3, neg_3
#   input_13 => mul_13
#   scale_8 => unsqueeze_58, unsqueeze_59
#   scale_9 => sigmoid_1
#   y_7 => add_16
# Graph fragment:
#   %sum_4 : Tensor "f32[1, 16][16, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %arg28_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %add_12 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_12]
#   %neg_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_12,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_13 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_12, %add_13), kwargs = {})
#   %add_16 : Tensor "f32[1, 16][16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, %arg28_1), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[1, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_16, 2), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, 3), kwargs = {})
#   %sigmoid_1 : Tensor "f32[1, 16, 1, 1][16, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_59,), kwargs = {})
#   %mul_13 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_1, %div_3), kwargs = {})
#   return %mul_13
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_14 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2764928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_14(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/2u/c2uwwarvuxoyfxysckh6ismzupxyib4ibbtiaukjtjqm4ufzggug.py
# Topologically Sorted Source Nodes: [input_15, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_15 => add_17, add_18, mul_14, mul_15, rsqrt_4, sub_4, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67
#   result => add_19
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg30_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %arg31_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %arg32_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_10 : Tensor "f32[1, 16, 120, 120][230400, 1, 1920, 16]cuda:0" = PlaceHolder[target=add_10]
#   %unsqueeze_60 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_61), kwargs = {})
#   %add_17 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_63), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_65), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg33_1, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_67), kwargs = {})
#   %add_19 : Tensor "f32[1, 16, 120, 120][230400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %add_10), kwargs = {})
#   return %add_19
triton_poi_fused__native_batch_norm_legit_no_training_add_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3686656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7l/c7lkjdffgaeavlecgbgpwg4ypn5sz5ouborvpgeb23tw6xwl2afn.py
# Topologically Sorted Source Nodes: [input_17, input_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_17 => add_20, add_21, mul_16, mul_17, rsqrt_5, sub_5, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75
#   input_18 => add_22, div_5, exp_5, neg_5
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 96, 120, 120][1382400, 1, 11520, 96]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg35_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %arg36_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %add_21 : Tensor "f32[1, 96, 120, 120][1382400, 1, 11520, 96]cuda:0" = PlaceHolder[target=add_21]
#   %unsqueeze_68 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_69), kwargs = {})
#   %add_20 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg36_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_71), kwargs = {})
#   %unsqueeze_72 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_73), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %add_21 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_75), kwargs = {})
#   %neg_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_21,), kwargs = {})
#   %exp_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_22 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[1, 96, 120, 120][1382400, 14400, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_21, %add_22), kwargs = {})
#   return %add_21,%div_5
triton_poi_fused__native_batch_norm_legit_no_training_silu_16 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16590336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/yw/cyw52d3h4xhxziyt6aanluht2x2ngaxtbinuco47jtwc5pgtezfo.py
# Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_20 => add_23, add_24, mul_18, mul_19, rsqrt_6, sub_6, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg40_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %arg41_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %unsqueeze_76 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_77), kwargs = {})
#   %add_23 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg41_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_79), kwargs = {})
#   %unsqueeze_80 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %unsqueeze_81), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %add_24 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %unsqueeze_83), kwargs = {})
#   return %add_24
triton_poi_fused__native_batch_norm_legit_no_training_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4148736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ym/cymim7dbeka3o27nognv76567xrmnymjvgfvk4c5spt7vipmf6hx.py
# Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_21 => add_25, div_6, exp_6, neg_6
#   scale_10 => mean_2
# Graph fragment:
#   %add_24 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=add_24]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_24,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_25 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_24, %add_25), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   return %buf28
triton_red_fused_mean_silu_18 = async_compile.triton('triton_red_fused_mean_silu_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1404672, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_18(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/xb/cxbuyb2h5n5tnxnpjuhvttf4vu3yhlgmcmnwqzcitbfcbo7e5vyi.py
# Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_21 => add_25, div_6, exp_6, neg_6
#   scale_10 => mean_2
# Graph fragment:
#   %buf28 : Tensor "f32[1, 96, 1, 1, 29][2784, 1, 2784, 2784, 96]cuda:0" = PlaceHolder[target=buf28]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_24,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_25 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_24, %add_25), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   return %buf29
triton_per_fused_mean_silu_19 = async_compile.triton('triton_per_fused_mean_silu_19', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 11904, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_19(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rt/crtvbja6ct4dbpkcmn3svred4736nt7ralhay2dhfsmcmt76u63y.py
# Topologically Sorted Source Nodes: [input_21, scale_10, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_9 => view_13
#   getitem_8 => unsqueeze_84
#   input_21 => add_25, div_6, exp_6, neg_6
#   mul_6 => mul_20
#   scale_10 => mean_2
#   v_4 => view_12
#   y_8 => sum_5
# Graph fragment:
#   %buf29 : Tensor "f32[1, 96, 1, 1][96, 1, 96, 96]cuda:0" = PlaceHolder[target=buf29]
#   %arg44_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0" = PlaceHolder[target=arg44_1]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_24,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_25 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_24, %add_25), kwargs = {})
#   %mean_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_6, [-1, -2], True), kwargs = {})
#   %view_12 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_2, [1, 96]), kwargs = {})
#   %unsqueeze_84 : Tensor "f32[1, 1, 96][96, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_12, 1), kwargs = {})
#   %view_13 : Tensor "f32[4, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg44_1, [4, 96]), kwargs = {})
#   %mul_20 : Tensor "f32[1, 4, 96][384, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_84, %view_13), kwargs = {})
#   %sum_5 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_20, [-1]), kwargs = {})
#   return %sum_5
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_20 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 16, 'r0_': 1920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_20(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
    r0_numel = 96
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 3600.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ev/cev7w2xumfpml7l7v6iq4exz3b4ofelgxsw65x7f6vgfyzzjtqah.py
# Topologically Sorted Source Nodes: [y_9, scale_11, scale_12, mul_7, flatten_11, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_11 => view_16
#   mul_7 => mul_21, unsqueeze_93, unsqueeze_94, unsqueeze_95, view_17
#   scale_11 => unsqueeze_85, unsqueeze_86
#   scale_12 => add_27, div_7, exp_7, neg_7, squeeze_4, squeeze_5
#   y_10 => sum_6
#   y_9 => add_26
# Graph fragment:
#   %sum_5 : Tensor "f32[1, 4][4, 1]cuda:0" = PlaceHolder[target=sum_5]
#   %arg45_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[96, 4, 1, 1][4, 1, 1, 1]cuda:0" = PlaceHolder[target=arg46_1]
#   %add_26 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_5, %arg45_1), kwargs = {})
#   %unsqueeze_85 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_26, 2), kwargs = {})
#   %unsqueeze_86 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_85, 3), kwargs = {})
#   %neg_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_86,), kwargs = {})
#   %exp_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_27 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_86, %add_27), kwargs = {})
#   %squeeze_4 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_7, 3), kwargs = {})
#   %squeeze_5 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_4, 2), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[1, 4, 1][4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_5, 2), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[1, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_93, 3), kwargs = {})
#   %view_17 : Tensor "f32[1, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_94, [1, 4]), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[1, 1, 4][4, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_17, 1), kwargs = {})
#   %view_16 : Tensor "f32[96, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg46_1, [96, 4]), kwargs = {})
#   %mul_21 : Tensor "f32[1, 96, 4][384, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_95, %view_16), kwargs = {})
#   %sum_6 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_21, [-1]), kwargs = {})
#   return %sum_6
triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_21 = async_compile.triton('triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_21(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 96
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (4*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr0 + (1))
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK])
    tmp14 = tl.load(in_ptr1 + (1))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp21 = tl.load(in_ptr2 + (1 + 4*x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (2))
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK])
    tmp26 = tl.load(in_ptr1 + (2))
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK])
    tmp33 = tl.load(in_ptr2 + (2 + 4*x0), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr0 + (3))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp38 = tl.load(in_ptr1 + (3))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp45 = tl.load(in_ptr2 + (3 + 4*x0), xmask, eviction_policy='evict_last')
    tmp4 = tmp1 + tmp3
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp16 = tmp13 + tmp15
    tmp17 = -tmp16
    tmp18 = libdevice.exp(tmp17)
    tmp19 = tmp18 + tmp7
    tmp20 = (tmp16 / tmp19)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp11 + tmp22
    tmp28 = tmp25 + tmp27
    tmp29 = -tmp28
    tmp30 = libdevice.exp(tmp29)
    tmp31 = tmp30 + tmp7
    tmp32 = (tmp28 / tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp23 + tmp34
    tmp40 = tmp37 + tmp39
    tmp41 = -tmp40
    tmp42 = libdevice.exp(tmp41)
    tmp43 = tmp42 + tmp7
    tmp44 = (tmp40 / tmp43)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp35 + tmp46
    tl.store(out_ptr0 + (x0), tmp47, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6j/c6jbnqlvt6dr6zl4zsrkq4wsrwalvijk3od56ehpd74hhqgxvlc6.py
# Topologically Sorted Source Nodes: [input_21, y_11, scale_13, scale_14, input_22], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_21 => add_25, div_6, exp_6, neg_6
#   input_22 => mul_22
#   scale_13 => unsqueeze_96, unsqueeze_97
#   scale_14 => sigmoid_2
#   y_11 => add_28
# Graph fragment:
#   %sum_6 : Tensor "f32[1, 96][96, 1]cuda:0" = PlaceHolder[target=sum_6]
#   %arg47_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %add_24 : Tensor "f32[1, 96, 60, 60][345600, 1, 5760, 96]cuda:0" = PlaceHolder[target=add_24]
#   %neg_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_24,), kwargs = {})
#   %exp_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_25 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_24, %add_25), kwargs = {})
#   %add_28 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_6, %arg47_1), kwargs = {})
#   %unsqueeze_96 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_28, 2), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, 3), kwargs = {})
#   %sigmoid_2 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_97,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 96, 60, 60][345600, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_2, %div_6), kwargs = {})
#   return %mul_22
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_22 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_22', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4147968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_22(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/px/cpxfhlnlvdfzvxynkbbde2j6dbiozcn4kw646uzgtoptpq3facli.py
# Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_24 => add_29, add_30, mul_23, mul_24, rsqrt_7, sub_7, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_104, unsqueeze_105, unsqueeze_98, unsqueeze_99
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg49_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %unsqueeze_98 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_99), kwargs = {})
#   %add_29 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg50_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg51_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_23, %unsqueeze_103), kwargs = {})
#   %unsqueeze_104 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %add_30 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %unsqueeze_105), kwargs = {})
#   return %add_30
triton_poi_fused__native_batch_norm_legit_no_training_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1037184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/im/cimolit6ghkfsrvgvskhdh3we7zejdum2hi3mmktw7ggo24mys53.py
# Topologically Sorted Source Nodes: [input_26, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_26 => add_31, add_32, mul_25, mul_26, rsqrt_8, sub_8, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111, unsqueeze_112, unsqueeze_113
#   input_27 => add_33, div_8, exp_8, neg_8
# Graph fragment:
#   %convolution_8 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg54_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %arg56_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %arg57_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %add_32 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_32]
#   %unsqueeze_106 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg54_1, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_107), kwargs = {})
#   %add_31 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg55_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_31,), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg56_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %unsqueeze_111), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %add_32 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %unsqueeze_113), kwargs = {})
#   %neg_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_32,), kwargs = {})
#   %exp_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_8,), kwargs = {})
#   %add_33 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_8, 1), kwargs = {})
#   %div_8 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %add_33), kwargs = {})
#   return %add_32,%div_8
triton_poi_fused__native_batch_norm_legit_no_training_silu_24 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6223104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/vf/cvf2adjjramimk7j2oikxoetd5h52yqv6egaynbcmzvejhplare7.py
# Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_29 => add_34, add_35, mul_27, mul_28, rsqrt_9, sub_9, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119, unsqueeze_120, unsqueeze_121
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg59_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %arg61_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg61_1]
#   %arg62_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %unsqueeze_114 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_115), kwargs = {})
#   %add_34 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg60_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_27 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg61_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_27, %unsqueeze_119), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %add_35 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_28, %unsqueeze_121), kwargs = {})
#   return %add_35
triton_poi_fused__native_batch_norm_legit_no_training_25 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_25', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6223104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_25(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/mk/cmkcs7nr35mtsh45pjpmftyxw3mj7g7bzvnqwtzq4sxrx5vbaa4a.py
# Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_30 => add_36, div_9, exp_9, neg_9
#   scale_15 => mean_3
# Graph fragment:
#   %add_35 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_35]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_35,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_36 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_35, %add_36), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   return %buf40
triton_red_fused_mean_silu_26 = async_compile.triton('triton_red_fused_mean_silu_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2107008, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_26(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/kq/ckq4ek2yg74dbkundjspkybp5oia4l76avwg4tyccj45zvotenuu.py
# Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_30 => add_36, div_9, exp_9, neg_9
#   scale_15 => mean_3
# Graph fragment:
#   %buf40 : Tensor "f32[1, 144, 1, 1, 29][4176, 1, 4176, 4176, 144]cuda:0" = PlaceHolder[target=buf40]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_35,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_36 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_35, %add_36), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   return %buf41
triton_per_fused_mean_silu_27 = async_compile.triton('triton_per_fused_mean_silu_27', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 17856, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_27(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c5/cc5d5p5jcxet3tmxddmpjmnx2lrtc6c7rm4j2jvdvop2ecwmewu2.py
# Topologically Sorted Source Nodes: [input_30, scale_15, v_6, getitem_12, flatten_13, mul_9, y_12], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_13 => view_19
#   getitem_12 => unsqueeze_122
#   input_30 => add_36, div_9, exp_9, neg_9
#   mul_9 => mul_29
#   scale_15 => mean_3
#   v_6 => view_18
#   y_12 => sum_7
# Graph fragment:
#   %buf41 : Tensor "f32[1, 144, 1, 1][144, 1, 144, 144]cuda:0" = PlaceHolder[target=buf41]
#   %arg63_1 : Tensor "f32[6, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=arg63_1]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_35,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_36 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_35, %add_36), kwargs = {})
#   %mean_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_9, [-1, -2], True), kwargs = {})
#   %view_18 : Tensor "f32[1, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_3, [1, 144]), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[1, 1, 144][144, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_18, 1), kwargs = {})
#   %view_19 : Tensor "f32[6, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg63_1, [6, 144]), kwargs = {})
#   %mul_29 : Tensor "f32[1, 6, 144][864, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_122, %view_19), kwargs = {})
#   %sum_7 : Tensor "f32[1, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_29, [-1]), kwargs = {})
#   return %sum_7
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 36, 'r0_': 4032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 6
    r0_numel = 144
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 144*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 3600.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6f/c6f3db76iav7vgogulze76xqgwnwr2rtnm2eayv4hwghikpblfk5.py
# Topologically Sorted Source Nodes: [y_13, scale_16, scale_17, mul_10, flatten_15, y_14], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_15 => view_22
#   mul_10 => mul_30, unsqueeze_131, unsqueeze_132, unsqueeze_133, view_23
#   scale_16 => unsqueeze_123, unsqueeze_124
#   scale_17 => add_38, div_10, exp_10, neg_10, squeeze_6, squeeze_7
#   y_13 => add_37
#   y_14 => sum_8
# Graph fragment:
#   %sum_7 : Tensor "f32[1, 6][6, 1]cuda:0" = PlaceHolder[target=sum_7]
#   %arg64_1 : Tensor "f32[6][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[144, 6, 1, 1][6, 1, 1, 1]cuda:0" = PlaceHolder[target=arg65_1]
#   %add_37 : Tensor "f32[1, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_7, %arg64_1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[1, 6, 1][6, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_37, 2), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_123, 3), kwargs = {})
#   %neg_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_124,), kwargs = {})
#   %exp_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_38 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_124, %add_38), kwargs = {})
#   %squeeze_6 : Tensor "f32[1, 6, 1][6, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_10, 3), kwargs = {})
#   %squeeze_7 : Tensor "f32[1, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_6, 2), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[1, 6, 1][6, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_7, 2), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[1, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_131, 3), kwargs = {})
#   %view_23 : Tensor "f32[1, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_132, [1, 6]), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[1, 1, 6][6, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_23, 1), kwargs = {})
#   %view_22 : Tensor "f32[144, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg65_1, [144, 6]), kwargs = {})
#   %mul_30 : Tensor "f32[1, 144, 6][864, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_133, %view_22), kwargs = {})
#   %sum_8 : Tensor "f32[1, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_30, [-1]), kwargs = {})
#   return %sum_8
triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29 = async_compile.triton('triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 18, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 144
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (0))
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK])
    tmp2 = tl.load(in_ptr1 + (0))
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK])
    tmp10 = tl.load(in_ptr2 + (6*x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr0 + (1))
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK])
    tmp14 = tl.load(in_ptr1 + (1))
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK])
    tmp21 = tl.load(in_ptr2 + (1 + 6*x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr0 + (2))
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK])
    tmp26 = tl.load(in_ptr1 + (2))
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK])
    tmp33 = tl.load(in_ptr2 + (2 + 6*x0), xmask, eviction_policy='evict_last')
    tmp36 = tl.load(in_ptr0 + (3))
    tmp37 = tl.broadcast_to(tmp36, [XBLOCK])
    tmp38 = tl.load(in_ptr1 + (3))
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK])
    tmp45 = tl.load(in_ptr2 + (3 + 6*x0), xmask, eviction_policy='evict_last')
    tmp48 = tl.load(in_ptr0 + (4))
    tmp49 = tl.broadcast_to(tmp48, [XBLOCK])
    tmp50 = tl.load(in_ptr1 + (4))
    tmp51 = tl.broadcast_to(tmp50, [XBLOCK])
    tmp57 = tl.load(in_ptr2 + (4 + 6*x0), xmask, eviction_policy='evict_last')
    tmp60 = tl.load(in_ptr0 + (5))
    tmp61 = tl.broadcast_to(tmp60, [XBLOCK])
    tmp62 = tl.load(in_ptr1 + (5))
    tmp63 = tl.broadcast_to(tmp62, [XBLOCK])
    tmp69 = tl.load(in_ptr2 + (5 + 6*x0), xmask, eviction_policy='evict_last')
    tmp4 = tmp1 + tmp3
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp11 = tmp9 * tmp10
    tmp16 = tmp13 + tmp15
    tmp17 = -tmp16
    tmp18 = libdevice.exp(tmp17)
    tmp19 = tmp18 + tmp7
    tmp20 = (tmp16 / tmp19)
    tmp22 = tmp20 * tmp21
    tmp23 = tmp11 + tmp22
    tmp28 = tmp25 + tmp27
    tmp29 = -tmp28
    tmp30 = libdevice.exp(tmp29)
    tmp31 = tmp30 + tmp7
    tmp32 = (tmp28 / tmp31)
    tmp34 = tmp32 * tmp33
    tmp35 = tmp23 + tmp34
    tmp40 = tmp37 + tmp39
    tmp41 = -tmp40
    tmp42 = libdevice.exp(tmp41)
    tmp43 = tmp42 + tmp7
    tmp44 = (tmp40 / tmp43)
    tmp46 = tmp44 * tmp45
    tmp47 = tmp35 + tmp46
    tmp52 = tmp49 + tmp51
    tmp53 = -tmp52
    tmp54 = libdevice.exp(tmp53)
    tmp55 = tmp54 + tmp7
    tmp56 = (tmp52 / tmp55)
    tmp58 = tmp56 * tmp57
    tmp59 = tmp47 + tmp58
    tmp64 = tmp61 + tmp63
    tmp65 = -tmp64
    tmp66 = libdevice.exp(tmp65)
    tmp67 = tmp66 + tmp7
    tmp68 = (tmp64 / tmp67)
    tmp70 = tmp68 * tmp69
    tmp71 = tmp59 + tmp70
    tl.store(out_ptr0 + (x0), tmp71, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s5/cs5eegmferx6rm5ztcgwkfv6fbg34a7k5bgeews6vjxz6ghd7nzb.py
# Topologically Sorted Source Nodes: [input_30, y_15, scale_18, scale_19, input_31], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_30 => add_36, div_9, exp_9, neg_9
#   input_31 => mul_31
#   scale_18 => unsqueeze_134, unsqueeze_135
#   scale_19 => sigmoid_3
#   y_15 => add_39
# Graph fragment:
#   %sum_8 : Tensor "f32[1, 144][144, 1]cuda:0" = PlaceHolder[target=sum_8]
#   %arg66_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %add_35 : Tensor "f32[1, 144, 60, 60][518400, 1, 8640, 144]cuda:0" = PlaceHolder[target=add_35]
#   %neg_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_35,), kwargs = {})
#   %exp_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_9,), kwargs = {})
#   %add_36 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_9, 1), kwargs = {})
#   %div_9 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_35, %add_36), kwargs = {})
#   %add_39 : Tensor "f32[1, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_8, %arg66_1), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[1, 144, 1][144, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_39, 2), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, 3), kwargs = {})
#   %sigmoid_3 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_135,), kwargs = {})
#   %mul_31 : Tensor "f32[1, 144, 60, 60][518400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_3, %div_9), kwargs = {})
#   return %mul_31
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6221952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/k7/ck7hp7phvcegfkxedir44ke63tx4qkakoeioz5anzgdt65fykeua.py
# Topologically Sorted Source Nodes: [input_33, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_33 => add_40, add_41, mul_32, mul_33, rsqrt_10, sub_10, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   result_1 => add_42
# Graph fragment:
#   %convolution_10 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=convolution_10]
#   %arg68_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %arg69_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %add_30 : Tensor "f32[1, 24, 60, 60][86400, 1, 1440, 24]cuda:0" = PlaceHolder[target=add_30]
#   %unsqueeze_136 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg68_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_10 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_137), kwargs = {})
#   %add_40 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg69_1, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_10, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg70_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_33 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_41 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_143), kwargs = {})
#   %add_42 : Tensor "f32[1, 24, 60, 60][86400, 3600, 60, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %add_30), kwargs = {})
#   return %add_42
triton_poi_fused__native_batch_norm_legit_no_training_add_31 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_31', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1382784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_31(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ws/cwsrkp3ydd7tm24r6qqj2zd2mtv7wrhivpv5xzwcsfognkupkc6v.py
# Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_47 => add_58, add_59, mul_45, mul_46, rsqrt_15, sub_15, unsqueeze_190, unsqueeze_191, unsqueeze_192, unsqueeze_193, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg97_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %unsqueeze_190 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, -1), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_190, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_191), kwargs = {})
#   %add_58 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_58,), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_193), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg99_1, -1), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, -1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_45, %unsqueeze_195), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_196, -1), kwargs = {})
#   %add_59 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_46, %unsqueeze_197), kwargs = {})
#   return %add_59
triton_poi_fused__native_batch_norm_legit_no_training_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1557504}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/m7/cm7lcds643aigrf63ua7q6h4o4k7zmdsfx27tqmdatr2jtzxqcbf.py
# Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_48 => add_60, div_15, exp_15, neg_15
#   scale_25 => mean_5
# Graph fragment:
#   %add_59 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=add_59]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_59,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_60 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_59, %add_60), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   return %buf64
triton_red_fused_mean_silu_33 = async_compile.triton('triton_red_fused_mean_silu_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 527616, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_33(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/hl/chle5x2wlky673ipvj6yzwrxbtx6hvk53bii4tzmjtjx4zwlkzgy.py
# Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_48 => add_60, div_15, exp_15, neg_15
#   scale_25 => mean_5
# Graph fragment:
#   %buf64 : Tensor "f32[1, 144, 1, 1, 8][1152, 1, 1152, 1152, 144]cuda:0" = PlaceHolder[target=buf64]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_59,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_60 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_59, %add_60), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   return %buf65
triton_per_fused_mean_silu_34 = async_compile.triton('triton_per_fused_mean_silu_34', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5760, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_34(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qv/cqvuoxeotm7xlj6versa72zxp72mifyqm4tdb6ejctq7nd5cerhr.py
# Topologically Sorted Source Nodes: [input_48, scale_25, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_21 => view_31
#   getitem_20 => unsqueeze_198
#   input_48 => add_60, div_15, exp_15, neg_15
#   mul_15 => mul_47
#   scale_25 => mean_5
#   v_10 => view_30
#   y_20 => sum_11
# Graph fragment:
#   %buf65 : Tensor "f32[1, 144, 1, 1][144, 1, 144, 144]cuda:0" = PlaceHolder[target=buf65]
#   %arg101_1 : Tensor "f32[6, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=arg101_1]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_59,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_60 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_59, %add_60), kwargs = {})
#   %mean_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_15, [-1, -2], True), kwargs = {})
#   %view_30 : Tensor "f32[1, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_5, [1, 144]), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[1, 1, 144][144, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_30, 1), kwargs = {})
#   %view_31 : Tensor "f32[6, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg101_1, [6, 144]), kwargs = {})
#   %mul_47 : Tensor "f32[1, 6, 144][864, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_198, %view_31), kwargs = {})
#   %sum_11 : Tensor "f32[1, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_47, [-1]), kwargs = {})
#   return %sum_11
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_35 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 36, 'r0_': 4032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_35(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 6
    r0_numel = 144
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 144*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 900.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/au/cauqluihviwi2c3wpwt4treuaz2yl37axmw73u4n2xeoh5vbabri.py
# Topologically Sorted Source Nodes: [input_48, y_23, scale_28, scale_29, input_49], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_48 => add_60, div_15, exp_15, neg_15
#   input_49 => mul_49
#   scale_28 => unsqueeze_210, unsqueeze_211
#   scale_29 => sigmoid_5
#   y_23 => add_63
# Graph fragment:
#   %sum_12 : Tensor "f32[1, 144][144, 1]cuda:0" = PlaceHolder[target=sum_12]
#   %arg104_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %add_59 : Tensor "f32[1, 144, 30, 30][129600, 1, 4320, 144]cuda:0" = PlaceHolder[target=add_59]
#   %neg_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_59,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_60 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_59, %add_60), kwargs = {})
#   %add_63 : Tensor "f32[1, 144][144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_12, %arg104_1), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[1, 144, 1][144, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_63, 2), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, 3), kwargs = {})
#   %sigmoid_5 : Tensor "f32[1, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_211,), kwargs = {})
#   %mul_49 : Tensor "f32[1, 144, 30, 30][129600, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_5, %div_15), kwargs = {})
#   return %mul_49
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_36 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1556352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_36(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/tp/ctpku7atmdfaw77seevdnjvj5gi63jd6q46gtthmgzqlrczhsoki.py
# Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_51 => add_64, add_65, mul_50, mul_51, rsqrt_16, sub_16, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215, unsqueeze_216, unsqueeze_217, unsqueeze_218, unsqueeze_219
# Graph fragment:
#   %convolution_16 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=convolution_16]
#   %arg106_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %arg107_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg107_1]
#   %arg108_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %arg109_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %unsqueeze_212 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_213), kwargs = {})
#   %add_64 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg107_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_215), kwargs = {})
#   %unsqueeze_216 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg108_1, -1), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_216, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_217), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg109_1, -1), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_218, -1), kwargs = {})
#   %add_65 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_219), kwargs = {})
#   return %add_65
triton_poi_fused__native_batch_norm_legit_no_training_37 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 432640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/62/c62bxgpk3qeslgxjtvk5knbkfdice7vg6mktp7uynoqvbsz2esba.py
# Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_53 => add_66, add_67, mul_52, mul_53, rsqrt_17, sub_17, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227
#   input_54 => add_68, div_17, exp_17, neg_17
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg111_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg111_1]
#   %arg112_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %add_67 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_67]
#   %unsqueeze_220 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg111_1, -1), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_220, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %unsqueeze_221), kwargs = {})
#   %add_66 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg112_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %unsqueeze_222 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_223 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_222, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_223), kwargs = {})
#   %unsqueeze_224 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg113_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %mul_53 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %unsqueeze_225), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %add_67 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_227), kwargs = {})
#   %neg_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_67,), kwargs = {})
#   %exp_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_17,), kwargs = {})
#   %add_68 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_17, 1), kwargs = {})
#   %div_17 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_67, %add_68), kwargs = {})
#   return %add_67,%div_17
triton_poi_fused__native_batch_norm_legit_no_training_silu_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2595840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ff/cffhtebetts7jg2jkxn3d6b5botadbiofepuggvm2vd7foosws5v.py
# Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_56 => add_69, add_70, mul_54, mul_55, rsqrt_18, sub_18, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235
# Graph fragment:
#   %convolution_18 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=convolution_18]
#   %arg116_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %arg119_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %unsqueeze_228 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg116_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_229), kwargs = {})
#   %add_69 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg117_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_69,), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %mul_54 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_231), kwargs = {})
#   %unsqueeze_232 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_232, -1), kwargs = {})
#   %mul_55 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_54, %unsqueeze_233), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg119_1, -1), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, -1), kwargs = {})
#   %add_70 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_55, %unsqueeze_235), kwargs = {})
#   return %add_70
triton_poi_fused__native_batch_norm_legit_no_training_39 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_39', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2595840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/fg/cfgg7nxwovvwlhmj6uwqn3ubdhhx5abxbd2aaxykbfyhxjn5pve4.py
# Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_57 => add_71, div_18, exp_18, neg_18
#   scale_30 => mean_6
# Graph fragment:
#   %add_70 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_70]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_70,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_71 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_70, %add_71), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   return %buf76
triton_red_fused_mean_silu_40 = async_compile.triton('triton_red_fused_mean_silu_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 879360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_40(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/bt/cbtxm6i53vfihoay4xyakte34iyl74hi6jmylc5mxmz4ha2sumrn.py
# Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_57 => add_71, div_18, exp_18, neg_18
#   scale_30 => mean_6
# Graph fragment:
#   %buf76 : Tensor "f32[1, 240, 1, 1, 8][1920, 1, 1920, 1920, 240]cuda:0" = PlaceHolder[target=buf76]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_70,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_71 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_70, %add_71), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   return %buf77
triton_per_fused_mean_silu_41 = async_compile.triton('triton_per_fused_mean_silu_41', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 9600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_41(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kf/ckfloxwqmaplnvna333i6qfgil6ungr4zmebbne2uxzg6yd2kcz7.py
# Topologically Sorted Source Nodes: [input_57, scale_30, v_12, getitem_24, flatten_25, mul_18, y_24], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_25 => view_37
#   getitem_24 => unsqueeze_236
#   input_57 => add_71, div_18, exp_18, neg_18
#   mul_18 => mul_56
#   scale_30 => mean_6
#   v_12 => view_36
#   y_24 => sum_13
# Graph fragment:
#   %buf77 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf77]
#   %arg120_1 : Tensor "f32[10, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=arg120_1]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_70,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_71 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_70, %add_71), kwargs = {})
#   %mean_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_18, [-1, -2], True), kwargs = {})
#   %view_36 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_6, [1, 240]), kwargs = {})
#   %unsqueeze_236 : Tensor "f32[1, 1, 240][240, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_36, 1), kwargs = {})
#   %view_37 : Tensor "f32[10, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg120_1, [10, 240]), kwargs = {})
#   %mul_56 : Tensor "f32[1, 10, 240][2400, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_236, %view_37), kwargs = {})
#   %sum_13 : Tensor "f32[1, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_56, [-1]), kwargs = {})
#   return %sum_13
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 80, 'r0_': 10560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 10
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 240*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 900.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sz/csz3pyinurz224mdjf7jrtckk3g7ua74krigzotccmdkrzg757fw.py
# Topologically Sorted Source Nodes: [y_25, scale_31, scale_32, mul_19, flatten_27, y_26], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_27 => view_40
#   mul_19 => mul_57, unsqueeze_245, unsqueeze_246, unsqueeze_247, view_41
#   scale_31 => unsqueeze_237, unsqueeze_238
#   scale_32 => add_73, div_19, exp_19, neg_19, squeeze_12, squeeze_13
#   y_25 => add_72
#   y_26 => sum_14
# Graph fragment:
#   %sum_13 : Tensor "f32[1, 10][10, 1]cuda:0" = PlaceHolder[target=sum_13]
#   %arg121_1 : Tensor "f32[10][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[240, 10, 1, 1][10, 1, 1, 1]cuda:0" = PlaceHolder[target=arg122_1]
#   %add_72 : Tensor "f32[1, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_13, %arg121_1), kwargs = {})
#   %unsqueeze_237 : Tensor "f32[1, 10, 1][10, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_72, 2), kwargs = {})
#   %unsqueeze_238 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_237, 3), kwargs = {})
#   %neg_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_238,), kwargs = {})
#   %exp_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_73 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_238, %add_73), kwargs = {})
#   %squeeze_12 : Tensor "f32[1, 10, 1][10, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_19, 3), kwargs = {})
#   %squeeze_13 : Tensor "f32[1, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_12, 2), kwargs = {})
#   %unsqueeze_245 : Tensor "f32[1, 10, 1][10, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_13, 2), kwargs = {})
#   %unsqueeze_246 : Tensor "f32[1, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_245, 3), kwargs = {})
#   %view_41 : Tensor "f32[1, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_246, [1, 10]), kwargs = {})
#   %unsqueeze_247 : Tensor "f32[1, 1, 10][10, 10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_41, 1), kwargs = {})
#   %view_40 : Tensor "f32[240, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg122_1, [240, 10]), kwargs = {})
#   %mul_57 : Tensor "f32[1, 240, 10][2400, 10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_247, %view_40), kwargs = {})
#   %sum_14 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_57, [-1]), kwargs = {})
#   return %sum_14
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1920, 'r0_': 9680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 10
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
    tmp8 = tl.load(in_ptr2 + (r0_1 + 10*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qx/cqxu5umadytbvffnu32lutiwlx6o7v3pbuvclmwrbjxqnzeqlr3o.py
# Topologically Sorted Source Nodes: [input_57, y_27, scale_33, scale_34, input_58], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_57 => add_71, div_18, exp_18, neg_18
#   input_58 => mul_58
#   scale_33 => unsqueeze_248, unsqueeze_249
#   scale_34 => sigmoid_6
#   y_27 => add_74
# Graph fragment:
#   %sum_14 : Tensor "f32[1, 240][240, 1]cuda:0" = PlaceHolder[target=sum_14]
#   %arg123_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %add_70 : Tensor "f32[1, 240, 30, 30][216000, 1, 7200, 240]cuda:0" = PlaceHolder[target=add_70]
#   %neg_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_70,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_71 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_70, %add_71), kwargs = {})
#   %add_74 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_14, %arg123_1), kwargs = {})
#   %unsqueeze_248 : Tensor "f32[1, 240, 1][240, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_74, 2), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, 3), kwargs = {})
#   %sigmoid_6 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_249,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 240, 30, 30][216000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_6, %div_18), kwargs = {})
#   return %mul_58
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2593920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/33/c33sqoreyojoyon3n4tdx2uxrlj2cfnj2qbcnqit6ea6wk3vptcn.py
# Topologically Sorted Source Nodes: [input_60, result_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_60 => add_75, add_76, mul_59, mul_60, rsqrt_19, sub_19, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253, unsqueeze_254, unsqueeze_255, unsqueeze_256, unsqueeze_257
#   result_3 => add_77
# Graph fragment:
#   %convolution_19 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=convolution_19]
#   %arg125_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %arg126_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %arg127_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %arg128_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %add_65 : Tensor "f32[1, 40, 30, 30][36000, 1, 1200, 40]cuda:0" = PlaceHolder[target=add_65]
#   %unsqueeze_250 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %sub_19 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_19, %unsqueeze_251), kwargs = {})
#   %add_75 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg126_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %unsqueeze_252 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %mul_59 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_253), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg127_1, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_59, %unsqueeze_255), kwargs = {})
#   %unsqueeze_256 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg128_1, -1), kwargs = {})
#   %unsqueeze_257 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_256, -1), kwargs = {})
#   %add_76 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_60, %unsqueeze_257), kwargs = {})
#   %add_77 : Tensor "f32[1, 40, 30, 30][36000, 900, 30, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_76, %add_65), kwargs = {})
#   return %add_77
triton_poi_fused__native_batch_norm_legit_no_training_add_45 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 576640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_45(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/lv/clvhhacr336z6nn5ufknui2bboryv23krzcg24f7mwf7zrktx2of.py
# Topologically Sorted Source Nodes: [input_74], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_74 => add_93, add_94, mul_72, mul_73, rsqrt_24, sub_24, unsqueeze_304, unsqueeze_305, unsqueeze_306, unsqueeze_307, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg154_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg154_1]
#   %arg155_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %arg156_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %arg157_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %unsqueeze_304 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg154_1, -1), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, -1), kwargs = {})
#   %sub_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_305), kwargs = {})
#   %add_93 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg155_1, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_93,), kwargs = {})
#   %unsqueeze_306 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_24, -1), kwargs = {})
#   %unsqueeze_307 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_306, -1), kwargs = {})
#   %mul_72 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %unsqueeze_307), kwargs = {})
#   %unsqueeze_308 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg156_1, -1), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, -1), kwargs = {})
#   %mul_73 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %unsqueeze_309), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg157_1, -1), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, -1), kwargs = {})
#   %add_94 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %unsqueeze_311), kwargs = {})
#   return %add_94
triton_poi_fused__native_batch_norm_legit_no_training_46 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_46', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 651840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/vs/cvsasrbtstphhxmjeaph5ewbzjrpgpg3a3djgcm3ud7aj6i2swgy.py
# Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_75 => add_95, div_24, exp_24, neg_24
#   scale_40 => mean_8
# Graph fragment:
#   %add_94 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=add_94]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_94,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_95 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, %add_95), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   return %buf100
triton_red_fused_mean_silu_47 = async_compile.triton('triton_red_fused_mean_silu_47', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 219840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_47(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/gn/cgnetle7e2suznscpsjhdftuk6bm7ttb6efiss32jw2tsxik3rp7.py
# Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_75 => add_95, div_24, exp_24, neg_24
#   scale_40 => mean_8
# Graph fragment:
#   %buf100 : Tensor "f32[1, 240, 1, 1, 2][480, 1, 480, 480, 240]cuda:0" = PlaceHolder[target=buf100]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_94,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_95 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, %add_95), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   return %buf101
triton_per_fused_mean_silu_48 = async_compile.triton('triton_per_fused_mean_silu_48', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_48(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qs/cqsre4tp62zqbkssn77wbaac2n6bmqrxelil2ok5fzhcdxxnzjt2.py
# Topologically Sorted Source Nodes: [input_75, scale_40, v_16, getitem_32, flatten_33, mul_24, y_32], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_33 => view_49
#   getitem_32 => unsqueeze_312
#   input_75 => add_95, div_24, exp_24, neg_24
#   mul_24 => mul_74
#   scale_40 => mean_8
#   v_16 => view_48
#   y_32 => sum_17
# Graph fragment:
#   %buf101 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf101]
#   %arg158_1 : Tensor "f32[10, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=arg158_1]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_94,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_95 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, %add_95), kwargs = {})
#   %mean_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_24, [-1, -2], True), kwargs = {})
#   %view_48 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_8, [1, 240]), kwargs = {})
#   %unsqueeze_312 : Tensor "f32[1, 1, 240][240, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_48, 1), kwargs = {})
#   %view_49 : Tensor "f32[10, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg158_1, [10, 240]), kwargs = {})
#   %mul_74 : Tensor "f32[1, 10, 240][2400, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_312, %view_49), kwargs = {})
#   %sum_17 : Tensor "f32[1, 10][10, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_74, [-1]), kwargs = {})
#   return %sum_17
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_49 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 80, 'r0_': 10560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_49(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 10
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 240*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 225.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/el/celpummuzlpocz7s45dzi2kypgoykss3lqi42bppaomvtbtwdhgz.py
# Topologically Sorted Source Nodes: [input_75, y_35, scale_43, scale_44, input_76], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_75 => add_95, div_24, exp_24, neg_24
#   input_76 => mul_76
#   scale_43 => unsqueeze_324, unsqueeze_325
#   scale_44 => sigmoid_8
#   y_35 => add_98
# Graph fragment:
#   %sum_18 : Tensor "f32[1, 240][240, 1]cuda:0" = PlaceHolder[target=sum_18]
#   %arg161_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %add_94 : Tensor "f32[1, 240, 15, 15][54000, 1, 3600, 240]cuda:0" = PlaceHolder[target=add_94]
#   %neg_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_94,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_95 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_94, %add_95), kwargs = {})
#   %add_98 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_18, %arg161_1), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[1, 240, 1][240, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_98, 2), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, 3), kwargs = {})
#   %sigmoid_8 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_325,), kwargs = {})
#   %mul_76 : Tensor "f32[1, 240, 15, 15][54000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_8, %div_24), kwargs = {})
#   return %mul_76
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_50 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_50', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 649920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_50(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/4i/c4ikbuz3mclds2x7c4hdqy57rkb7jxugexqp5x5xvrncpq6hbo2j.py
# Topologically Sorted Source Nodes: [input_78], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_78 => add_100, add_99, mul_77, mul_78, rsqrt_25, sub_25, unsqueeze_326, unsqueeze_327, unsqueeze_328, unsqueeze_329, unsqueeze_330, unsqueeze_331, unsqueeze_332, unsqueeze_333
# Graph fragment:
#   %convolution_25 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg163_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg163_1]
#   %arg164_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg164_1]
#   %arg165_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg165_1]
#   %arg166_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg166_1]
#   %unsqueeze_326 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg163_1, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_327), kwargs = {})
#   %add_99 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg164_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_99,), kwargs = {})
#   %unsqueeze_328 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_329 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_328, -1), kwargs = {})
#   %mul_77 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_329), kwargs = {})
#   %unsqueeze_330 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg165_1, -1), kwargs = {})
#   %unsqueeze_331 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_330, -1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %unsqueeze_331), kwargs = {})
#   %unsqueeze_332 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg166_1, -1), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_332, -1), kwargs = {})
#   %add_100 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %unsqueeze_333), kwargs = {})
#   return %add_100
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 217280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/p3/cp36uhtw6chdefmhap4vvd4gozz6t6yqspjckioqyx2vrl7jqgfx.py
# Topologically Sorted Source Nodes: [input_80, input_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_80 => add_101, add_102, mul_79, mul_80, rsqrt_26, sub_26, unsqueeze_334, unsqueeze_335, unsqueeze_336, unsqueeze_337, unsqueeze_338, unsqueeze_339, unsqueeze_340, unsqueeze_341
#   input_81 => add_103, div_26, exp_26, neg_26
# Graph fragment:
#   %convolution_26 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=convolution_26]
#   %arg168_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg168_1]
#   %arg169_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %arg170_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg170_1]
#   %arg171_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg171_1]
#   %add_102 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_102]
#   %unsqueeze_334 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg168_1, -1), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, -1), kwargs = {})
#   %sub_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_335), kwargs = {})
#   %add_101 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg169_1, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_101,), kwargs = {})
#   %unsqueeze_336 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_26, -1), kwargs = {})
#   %unsqueeze_337 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_336, -1), kwargs = {})
#   %mul_79 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %unsqueeze_337), kwargs = {})
#   %unsqueeze_338 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg170_1, -1), kwargs = {})
#   %unsqueeze_339 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_338, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %unsqueeze_339), kwargs = {})
#   %unsqueeze_340 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg171_1, -1), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_340, -1), kwargs = {})
#   %add_102 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_80, %unsqueeze_341), kwargs = {})
#   %neg_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_102,), kwargs = {})
#   %exp_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_26,), kwargs = {})
#   %add_103 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_26, 1), kwargs = {})
#   %div_26 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_102, %add_103), kwargs = {})
#   return %add_102,%div_26
triton_poi_fused__native_batch_norm_legit_no_training_silu_52 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1303680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/uj/cujo3enqsbob4kxjrppumxusi7nznu2clh5gn5wrp4dbbujj7irh.py
# Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_83 => add_104, add_105, mul_81, mul_82, rsqrt_27, sub_27, unsqueeze_342, unsqueeze_343, unsqueeze_344, unsqueeze_345, unsqueeze_346, unsqueeze_347, unsqueeze_348, unsqueeze_349
# Graph fragment:
#   %convolution_27 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=convolution_27]
#   %arg173_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg173_1]
#   %arg174_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg174_1]
#   %arg175_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %arg176_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg176_1]
#   %unsqueeze_342 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg173_1, -1), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_342, -1), kwargs = {})
#   %sub_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_27, %unsqueeze_343), kwargs = {})
#   %add_104 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg174_1, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_104,), kwargs = {})
#   %unsqueeze_344 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_27, -1), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_344, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %unsqueeze_345), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg175_1, -1), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %unsqueeze_347), kwargs = {})
#   %unsqueeze_348 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg176_1, -1), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_348, -1), kwargs = {})
#   %add_105 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_82, %unsqueeze_349), kwargs = {})
#   return %add_105
triton_poi_fused__native_batch_norm_legit_no_training_53 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_53', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1303680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_53(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/5u/c5ui2s36rfzcac7qrocwk32nqpdcm4k4twwjrw2vd5eebk6vua26.py
# Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_84 => add_106, div_27, exp_27, neg_27
#   scale_45 => mean_9
# Graph fragment:
#   %add_105 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_105]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_105,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_106 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_105, %add_106), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   return %buf112
triton_red_fused_mean_silu_54 = async_compile.triton('triton_red_fused_mean_silu_54', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_54', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 439680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_54(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/sp/csp23lrqfo75p7pkt5qukabrwf4pfycbs7gv7bbc2eaer7vsiv2w.py
# Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_84 => add_106, div_27, exp_27, neg_27
#   scale_45 => mean_9
# Graph fragment:
#   %buf112 : Tensor "f32[1, 480, 1, 1, 2][960, 1, 960, 960, 480]cuda:0" = PlaceHolder[target=buf112]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_105,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_106 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_105, %add_106), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   return %buf113
triton_per_fused_mean_silu_55 = async_compile.triton('triton_per_fused_mean_silu_55', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_55', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 7680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_55(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tu/ctumh3jlfkaktpgwnpxfdvy7fjtlvssrnp2sl3du7zvbld7723ru.py
# Topologically Sorted Source Nodes: [input_84, scale_45, v_18, getitem_36, flatten_37, mul_27, y_36], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_37 => view_55
#   getitem_36 => unsqueeze_350
#   input_84 => add_106, div_27, exp_27, neg_27
#   mul_27 => mul_83
#   scale_45 => mean_9
#   v_18 => view_54
#   y_36 => sum_19
# Graph fragment:
#   %buf113 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=buf113]
#   %arg177_1 : Tensor "f32[20, 480, 1, 1][480, 1, 1, 1]cuda:0" = PlaceHolder[target=arg177_1]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_105,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_106 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_105, %add_106), kwargs = {})
#   %mean_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_27, [-1, -2], True), kwargs = {})
#   %view_54 : Tensor "f32[1, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_9, [1, 480]), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[1, 1, 480][480, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_54, 1), kwargs = {})
#   %view_55 : Tensor "f32[20, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg177_1, [20, 480]), kwargs = {})
#   %mul_83 : Tensor "f32[1, 20, 480][9600, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_350, %view_55), kwargs = {})
#   %sum_19 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_83, [-1]), kwargs = {})
#   return %sum_19
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 160, 'r0_': 40320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 20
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 480*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 225.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7g/c7gmqyau2v4gmc5uxz4hrj3gjfzeblj7rtja5dm5lvwqolget3zq.py
# Topologically Sorted Source Nodes: [y_37, scale_46, scale_47, mul_28, flatten_39, y_38], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_39 => view_58
#   mul_28 => mul_84, unsqueeze_359, unsqueeze_360, unsqueeze_361, view_59
#   scale_46 => unsqueeze_351, unsqueeze_352
#   scale_47 => add_108, div_28, exp_28, neg_28, squeeze_18, squeeze_19
#   y_37 => add_107
#   y_38 => sum_20
# Graph fragment:
#   %sum_19 : Tensor "f32[1, 20][20, 1]cuda:0" = PlaceHolder[target=sum_19]
#   %arg178_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %arg179_1 : Tensor "f32[480, 20, 1, 1][20, 1, 1, 1]cuda:0" = PlaceHolder[target=arg179_1]
#   %add_107 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_19, %arg178_1), kwargs = {})
#   %unsqueeze_351 : Tensor "f32[1, 20, 1][20, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_107, 2), kwargs = {})
#   %unsqueeze_352 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_351, 3), kwargs = {})
#   %neg_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_352,), kwargs = {})
#   %exp_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_108 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_352, %add_108), kwargs = {})
#   %squeeze_18 : Tensor "f32[1, 20, 1][20, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_28, 3), kwargs = {})
#   %squeeze_19 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_18, 2), kwargs = {})
#   %unsqueeze_359 : Tensor "f32[1, 20, 1][20, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_19, 2), kwargs = {})
#   %unsqueeze_360 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_359, 3), kwargs = {})
#   %view_59 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_360, [1, 20]), kwargs = {})
#   %unsqueeze_361 : Tensor "f32[1, 1, 20][20, 20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_59, 1), kwargs = {})
#   %view_58 : Tensor "f32[480, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg179_1, [480, 20]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 480, 20][9600, 20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_361, %view_58), kwargs = {})
#   %sum_20 : Tensor "f32[1, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_84, [-1]), kwargs = {})
#   return %sum_20
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3840, 'r0_': 38560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 480
    r0_numel = 20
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
    tmp8 = tl.load(in_ptr2 + (r0_1 + 20*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e2/ce274yufa3syfc5eginrlfe57ehenuwxapcnit3oorjfi6sqhyla.py
# Topologically Sorted Source Nodes: [input_84, y_39, scale_48, scale_49, input_85], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_84 => add_106, div_27, exp_27, neg_27
#   input_85 => mul_85
#   scale_48 => unsqueeze_362, unsqueeze_363
#   scale_49 => sigmoid_9
#   y_39 => add_109
# Graph fragment:
#   %sum_20 : Tensor "f32[1, 480][480, 1]cuda:0" = PlaceHolder[target=sum_20]
#   %arg180_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %add_105 : Tensor "f32[1, 480, 15, 15][108000, 1, 7200, 480]cuda:0" = PlaceHolder[target=add_105]
#   %neg_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_105,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_106 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_105, %add_106), kwargs = {})
#   %add_109 : Tensor "f32[1, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_20, %arg180_1), kwargs = {})
#   %unsqueeze_362 : Tensor "f32[1, 480, 1][480, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_109, 2), kwargs = {})
#   %unsqueeze_363 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_362, 3), kwargs = {})
#   %sigmoid_9 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_363,), kwargs = {})
#   %mul_85 : Tensor "f32[1, 480, 15, 15][108000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_9, %div_27), kwargs = {})
#   return %mul_85
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1299840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7b/c7bylqxnhaoz6f3ku5ntnkupcmnzsgw3lbx7ea5llvqozun6m6n2.py
# Topologically Sorted Source Nodes: [input_87, result_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_87 => add_110, add_111, mul_86, mul_87, rsqrt_28, sub_28, unsqueeze_364, unsqueeze_365, unsqueeze_366, unsqueeze_367, unsqueeze_368, unsqueeze_369, unsqueeze_370, unsqueeze_371
#   result_5 => add_112
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=convolution_28]
#   %arg182_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %arg184_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg184_1]
#   %arg185_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %add_100 : Tensor "f32[1, 80, 15, 15][18000, 1, 1200, 80]cuda:0" = PlaceHolder[target=add_100]
#   %unsqueeze_364 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_365 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_364, -1), kwargs = {})
#   %sub_28 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_365), kwargs = {})
#   %add_110 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg183_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_110,), kwargs = {})
#   %unsqueeze_366 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_367 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_366, -1), kwargs = {})
#   %mul_86 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_367), kwargs = {})
#   %unsqueeze_368 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg184_1, -1), kwargs = {})
#   %unsqueeze_369 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %unsqueeze_369), kwargs = {})
#   %unsqueeze_370 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_371 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, -1), kwargs = {})
#   %add_111 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_371), kwargs = {})
#   %add_112 : Tensor "f32[1, 80, 15, 15][18000, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_111, %add_100), kwargs = {})
#   return %add_112
triton_poi_fused__native_batch_norm_legit_no_training_add_59 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_59', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_59', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 289280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_59(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7x/c7x67t2an64l762izyun66xsgdn52yeed5uxuou6353icxtkigrd.py
# Topologically Sorted Source Nodes: [input_114], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_114 => add_146, add_147, mul_113, mul_114, rsqrt_37, sub_37, unsqueeze_478, unsqueeze_479, unsqueeze_480, unsqueeze_481, unsqueeze_482, unsqueeze_483, unsqueeze_484, unsqueeze_485
# Graph fragment:
#   %convolution_37 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=convolution_37]
#   %arg239_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %arg240_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %arg241_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg241_1]
#   %arg242_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %unsqueeze_478 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_479 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_478, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %unsqueeze_479), kwargs = {})
#   %add_146 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg240_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_146,), kwargs = {})
#   %unsqueeze_480 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_481 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_480, -1), kwargs = {})
#   %mul_113 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_481), kwargs = {})
#   %unsqueeze_482 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_483 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_482, -1), kwargs = {})
#   %mul_114 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_113, %unsqueeze_483), kwargs = {})
#   %unsqueeze_484 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_485 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_484, -1), kwargs = {})
#   %add_147 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_114, %unsqueeze_485), kwargs = {})
#   return %add_147
triton_poi_fused__native_batch_norm_legit_no_training_60 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_60', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 304192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_60(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/kd/ckdjefqewy3j6vf2jhci5dd6ptyvfrj4h2g4665widlhtubohsvs.py
# Topologically Sorted Source Nodes: [input_116, input_117], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_116 => add_148, add_149, mul_115, mul_116, rsqrt_38, sub_38, unsqueeze_486, unsqueeze_487, unsqueeze_488, unsqueeze_489, unsqueeze_490, unsqueeze_491, unsqueeze_492, unsqueeze_493
#   input_117 => add_150, div_38, exp_38, neg_38
# Graph fragment:
#   %convolution_38 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=convolution_38]
#   %arg244_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg244_1]
#   %arg245_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg245_1]
#   %arg246_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg246_1]
#   %arg247_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %add_149 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_149]
#   %unsqueeze_486 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_487 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_486, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_38, %unsqueeze_487), kwargs = {})
#   %add_148 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg245_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_148,), kwargs = {})
#   %unsqueeze_488 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_489 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_488, -1), kwargs = {})
#   %mul_115 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_489), kwargs = {})
#   %unsqueeze_490 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg246_1, -1), kwargs = {})
#   %unsqueeze_491 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_490, -1), kwargs = {})
#   %mul_116 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_115, %unsqueeze_491), kwargs = {})
#   %unsqueeze_492 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg247_1, -1), kwargs = {})
#   %unsqueeze_493 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_492, -1), kwargs = {})
#   %add_149 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_116, %unsqueeze_493), kwargs = {})
#   %neg_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_149,), kwargs = {})
#   %exp_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_38,), kwargs = {})
#   %add_150 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_38, 1), kwargs = {})
#   %div_38 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_149, %add_150), kwargs = {})
#   return %add_149,%div_38
triton_poi_fused__native_batch_norm_legit_no_training_silu_61 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_61', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_61', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1825152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_61(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/no/cno3wcde7pzgl7yaxnry6mk2eudhd45jartqje4fwc5xibvpia2n.py
# Topologically Sorted Source Nodes: [input_119], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_119 => add_151, add_152, mul_117, mul_118, rsqrt_39, sub_39, unsqueeze_494, unsqueeze_495, unsqueeze_496, unsqueeze_497, unsqueeze_498, unsqueeze_499, unsqueeze_500, unsqueeze_501
# Graph fragment:
#   %convolution_39 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=convolution_39]
#   %arg249_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg249_1]
#   %arg250_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %arg251_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg251_1]
#   %arg252_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg252_1]
#   %unsqueeze_494 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg249_1, -1), kwargs = {})
#   %unsqueeze_495 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_494, -1), kwargs = {})
#   %sub_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_39, %unsqueeze_495), kwargs = {})
#   %add_151 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg250_1, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_151,), kwargs = {})
#   %unsqueeze_496 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_39, -1), kwargs = {})
#   %unsqueeze_497 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_496, -1), kwargs = {})
#   %mul_117 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_497), kwargs = {})
#   %unsqueeze_498 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg251_1, -1), kwargs = {})
#   %unsqueeze_499 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_498, -1), kwargs = {})
#   %mul_118 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_117, %unsqueeze_499), kwargs = {})
#   %unsqueeze_500 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg252_1, -1), kwargs = {})
#   %unsqueeze_501 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_500, -1), kwargs = {})
#   %add_152 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_118, %unsqueeze_501), kwargs = {})
#   return %add_152
triton_poi_fused__native_batch_norm_legit_no_training_62 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_62', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_62', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1825152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_62(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/op/copola4vicib66b2k7adotogmamwdpbqkaeup7f7e44xkstury5v.py
# Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_120 => add_153, div_39, exp_39, neg_39
#   scale_65 => mean_13
# Graph fragment:
#   %add_152 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_152]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_152,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_153 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_152, %add_153), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   return %buf160
triton_red_fused_mean_silu_63 = async_compile.triton('triton_red_fused_mean_silu_63', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_63', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 615552, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_63(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/po/cpopzwz2453dbcbhktxuxxkhjgnasszvkppho7kz54ulgbofhjf5.py
# Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_120 => add_153, div_39, exp_39, neg_39
#   scale_65 => mean_13
# Graph fragment:
#   %buf160 : Tensor "f32[1, 672, 1, 1, 2][1344, 1, 1344, 1344, 672]cuda:0" = PlaceHolder[target=buf160]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_152,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_153 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_152, %add_153), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   return %buf161
triton_per_fused_mean_silu_64 = async_compile.triton('triton_per_fused_mean_silu_64', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_64', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 10752, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_64(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hv/chvpl2nzx6pjeeyyfgnrjr3amf76w2q2zjlrsko6vmmzpltj3c5y.py
# Topologically Sorted Source Nodes: [input_120, scale_65, v_26, getitem_52, flatten_53, mul_39, y_52], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_53 => view_79
#   getitem_52 => unsqueeze_502
#   input_120 => add_153, div_39, exp_39, neg_39
#   mul_39 => mul_119
#   scale_65 => mean_13
#   v_26 => view_78
#   y_52 => sum_27
# Graph fragment:
#   %buf161 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf161]
#   %arg253_1 : Tensor "f32[28, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=arg253_1]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_152,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_153 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_152, %add_153), kwargs = {})
#   %mean_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_39, [-1, -2], True), kwargs = {})
#   %view_78 : Tensor "f32[1, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_13, [1, 672]), kwargs = {})
#   %unsqueeze_502 : Tensor "f32[1, 1, 672][672, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_78, 1), kwargs = {})
#   %view_79 : Tensor "f32[28, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg253_1, [28, 672]), kwargs = {})
#   %mul_119 : Tensor "f32[1, 28, 672][18816, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_502, %view_79), kwargs = {})
#   %sum_27 : Tensor "f32[1, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_119, [-1]), kwargs = {})
#   return %sum_27
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 224, 'r0_': 77952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 28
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 672*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 225.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/24/c244vbphc6hletfxv5aczgxgcxqxdx4y53qn2y4tcrc4wfdckqyf.py
# Topologically Sorted Source Nodes: [y_53, scale_66, scale_67, mul_40, flatten_55, y_54], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_55 => view_82
#   mul_40 => mul_120, unsqueeze_511, unsqueeze_512, unsqueeze_513, view_83
#   scale_66 => unsqueeze_503, unsqueeze_504
#   scale_67 => add_155, div_40, exp_40, neg_40, squeeze_26, squeeze_27
#   y_53 => add_154
#   y_54 => sum_28
# Graph fragment:
#   %sum_27 : Tensor "f32[1, 28][28, 1]cuda:0" = PlaceHolder[target=sum_27]
#   %arg254_1 : Tensor "f32[28][1]cuda:0" = PlaceHolder[target=arg254_1]
#   %arg255_1 : Tensor "f32[672, 28, 1, 1][28, 1, 1, 1]cuda:0" = PlaceHolder[target=arg255_1]
#   %add_154 : Tensor "f32[1, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_27, %arg254_1), kwargs = {})
#   %unsqueeze_503 : Tensor "f32[1, 28, 1][28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_154, 2), kwargs = {})
#   %unsqueeze_504 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_503, 3), kwargs = {})
#   %neg_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_504,), kwargs = {})
#   %exp_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_40,), kwargs = {})
#   %add_155 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_40, 1), kwargs = {})
#   %div_40 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_504, %add_155), kwargs = {})
#   %squeeze_26 : Tensor "f32[1, 28, 1][28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_40, 3), kwargs = {})
#   %squeeze_27 : Tensor "f32[1, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_26, 2), kwargs = {})
#   %unsqueeze_511 : Tensor "f32[1, 28, 1][28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_27, 2), kwargs = {})
#   %unsqueeze_512 : Tensor "f32[1, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_511, 3), kwargs = {})
#   %view_83 : Tensor "f32[1, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_512, [1, 28]), kwargs = {})
#   %unsqueeze_513 : Tensor "f32[1, 1, 28][28, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_83, 1), kwargs = {})
#   %view_82 : Tensor "f32[672, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg255_1, [672, 28]), kwargs = {})
#   %mul_120 : Tensor "f32[1, 672, 28][18816, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_513, %view_82), kwargs = {})
#   %sum_28 : Tensor "f32[1, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_120, [-1]), kwargs = {})
#   return %sum_28
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5376, 'r0_': 75488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 672
    r0_numel = 28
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
    tmp8 = tl.load(in_ptr2 + (r0_1 + 28*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/43/c433i7ietmoaaesihwovfhrzg2r2jwtdhcgibgkb6dzwhi3jdbtb.py
# Topologically Sorted Source Nodes: [input_120, y_55, scale_68, scale_69, input_121], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_120 => add_153, div_39, exp_39, neg_39
#   input_121 => mul_121
#   scale_68 => unsqueeze_514, unsqueeze_515
#   scale_69 => sigmoid_13
#   y_55 => add_156
# Graph fragment:
#   %sum_28 : Tensor "f32[1, 672][672, 1]cuda:0" = PlaceHolder[target=sum_28]
#   %arg256_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg256_1]
#   %add_152 : Tensor "f32[1, 672, 15, 15][151200, 1, 10080, 672]cuda:0" = PlaceHolder[target=add_152]
#   %neg_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_152,), kwargs = {})
#   %exp_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_39,), kwargs = {})
#   %add_153 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_39, 1), kwargs = {})
#   %div_39 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_152, %add_153), kwargs = {})
#   %add_156 : Tensor "f32[1, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_28, %arg256_1), kwargs = {})
#   %unsqueeze_514 : Tensor "f32[1, 672, 1][672, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_156, 2), kwargs = {})
#   %unsqueeze_515 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_514, 3), kwargs = {})
#   %sigmoid_13 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_515,), kwargs = {})
#   %mul_121 : Tensor "f32[1, 672, 15, 15][151200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_13, %div_39), kwargs = {})
#   return %mul_121
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1819776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/wx/cwx5ew2l3y7dsclrx2tusu6d7qq3ud7tqipig74mxkrlfwqgaidg.py
# Topologically Sorted Source Nodes: [input_123, result_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_123 => add_157, add_158, mul_122, mul_123, rsqrt_40, sub_40, unsqueeze_516, unsqueeze_517, unsqueeze_518, unsqueeze_519, unsqueeze_520, unsqueeze_521, unsqueeze_522, unsqueeze_523
#   result_8 => add_159
# Graph fragment:
#   %convolution_40 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=convolution_40]
#   %arg258_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg258_1]
#   %arg259_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg259_1]
#   %arg260_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg260_1]
#   %arg261_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg261_1]
#   %add_147 : Tensor "f32[1, 112, 15, 15][25200, 1, 1680, 112]cuda:0" = PlaceHolder[target=add_147]
#   %unsqueeze_516 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg258_1, -1), kwargs = {})
#   %unsqueeze_517 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_516, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_517), kwargs = {})
#   %add_157 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg259_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_157,), kwargs = {})
#   %unsqueeze_518 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_519 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_518, -1), kwargs = {})
#   %mul_122 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_519), kwargs = {})
#   %unsqueeze_520 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg260_1, -1), kwargs = {})
#   %unsqueeze_521 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_520, -1), kwargs = {})
#   %mul_123 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_122, %unsqueeze_521), kwargs = {})
#   %unsqueeze_522 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg261_1, -1), kwargs = {})
#   %unsqueeze_523 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_522, -1), kwargs = {})
#   %add_158 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_123, %unsqueeze_523), kwargs = {})
#   %add_159 : Tensor "f32[1, 112, 15, 15][25200, 225, 15, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_158, %add_147), kwargs = {})
#   return %add_159
triton_poi_fused__native_batch_norm_legit_no_training_add_68 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_68', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_68', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 404992}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_68(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/xb/cxb6phhgrbuc2kyfzserkxjnvaglymws2wn7yqfqsawoyccqhe7v.py
# Topologically Sorted Source Nodes: [input_146, input_147, scale_80], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_146 => add_187, add_188, mul_144, mul_145, rsqrt_48, sub_48, unsqueeze_608, unsqueeze_609, unsqueeze_610, unsqueeze_611, unsqueeze_612, unsqueeze_613, unsqueeze_614, unsqueeze_615
#   input_147 => add_189, div_48, exp_48, neg_48
#   scale_80 => mean_16
# Graph fragment:
#   %convolution_48 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=convolution_48]
#   %arg306_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg306_1]
#   %arg307_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg307_1]
#   %arg308_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg308_1]
#   %arg309_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg309_1]
#   %add_188 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=add_188]
#   %unsqueeze_608 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg306_1, -1), kwargs = {})
#   %unsqueeze_609 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_608, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_609), kwargs = {})
#   %add_187 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg307_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_187,), kwargs = {})
#   %unsqueeze_610 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_611 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_610, -1), kwargs = {})
#   %mul_144 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_611), kwargs = {})
#   %unsqueeze_612 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg308_1, -1), kwargs = {})
#   %unsqueeze_613 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_612, -1), kwargs = {})
#   %mul_145 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_144, %unsqueeze_613), kwargs = {})
#   %unsqueeze_614 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg309_1, -1), kwargs = {})
#   %unsqueeze_615 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_614, -1), kwargs = {})
#   %add_188 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_145, %unsqueeze_615), kwargs = {})
#   %neg_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_188,), kwargs = {})
#   %exp_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_189 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_188, %add_189), kwargs = {})
#   %mean_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_48, [-1, -2], True), kwargs = {})
#   return %add_188,%buf196
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 532224, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(in_out_ptr0 + (x0 + 672*r0_1), tmp11, xmask)
    tl.store(out_ptr0 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mg/cmgs6scw3z4lb5l7emcr2p4zmurwr5b76isf7e6yig6i5i3rbriq.py
# Topologically Sorted Source Nodes: [input_147, scale_80, v_32, getitem_64, flatten_65, mul_48, y_64], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_65 => view_97
#   getitem_64 => unsqueeze_616
#   input_147 => add_189, div_48, exp_48, neg_48
#   mul_48 => mul_146
#   scale_80 => mean_16
#   v_32 => view_96
#   y_64 => sum_33
# Graph fragment:
#   %buf196 : Tensor "f32[1, 672, 1, 1][672, 1, 672, 672]cuda:0" = PlaceHolder[target=buf196]
#   %arg310_1 : Tensor "f32[28, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=arg310_1]
#   %neg_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_188,), kwargs = {})
#   %exp_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_189 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_188, %add_189), kwargs = {})
#   %mean_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_48, [-1, -2], True), kwargs = {})
#   %view_96 : Tensor "f32[1, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_16, [1, 672]), kwargs = {})
#   %unsqueeze_616 : Tensor "f32[1, 1, 672][672, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_96, 1), kwargs = {})
#   %view_97 : Tensor "f32[28, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg310_1, [28, 672]), kwargs = {})
#   %mul_146 : Tensor "f32[1, 28, 672][18816, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_616, %view_97), kwargs = {})
#   %sum_33 : Tensor "f32[1, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_146, [-1]), kwargs = {})
#   return %sum_33
triton_per_fused_mean_mul_silu_sum_unsqueeze_view_70 = async_compile.triton('triton_per_fused_mean_mul_silu_sum_unsqueeze_view_70', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_silu_sum_unsqueeze_view_70', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 224, 'r0_': 77952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_silu_sum_unsqueeze_view_70(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 28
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 672*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 64.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7j/c7j5cujh6xxrnjf6gigmdffkzyg5kso6pzqizmecyjjziaa6mwcm.py
# Topologically Sorted Source Nodes: [input_147, y_67, scale_83, scale_84, input_148], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_147 => add_189, div_48, exp_48, neg_48
#   input_148 => mul_148
#   scale_83 => unsqueeze_628, unsqueeze_629
#   scale_84 => sigmoid_16
#   y_67 => add_192
# Graph fragment:
#   %sum_34 : Tensor "f32[1, 672][672, 1]cuda:0" = PlaceHolder[target=sum_34]
#   %arg313_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg313_1]
#   %add_188 : Tensor "f32[1, 672, 8, 8][43008, 1, 5376, 672]cuda:0" = PlaceHolder[target=add_188]
#   %neg_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_188,), kwargs = {})
#   %exp_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_189 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_188, %add_189), kwargs = {})
#   %add_192 : Tensor "f32[1, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_34, %arg313_1), kwargs = {})
#   %unsqueeze_628 : Tensor "f32[1, 672, 1][672, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_192, 2), kwargs = {})
#   %unsqueeze_629 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_628, 3), kwargs = {})
#   %sigmoid_16 : Tensor "f32[1, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_629,), kwargs = {})
#   %mul_148 : Tensor "f32[1, 672, 8, 8][43008, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_16, %div_48), kwargs = {})
#   return %mul_148
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_71 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_71', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_71', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 521472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_71(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/qi/cqinqpx7diztzaopfmslc3r5kfoieubu3wl4shhhxxhil7tm7vgy.py
# Topologically Sorted Source Nodes: [input_150], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_150 => add_193, add_194, mul_149, mul_150, rsqrt_49, sub_49, unsqueeze_630, unsqueeze_631, unsqueeze_632, unsqueeze_633, unsqueeze_634, unsqueeze_635, unsqueeze_636, unsqueeze_637
# Graph fragment:
#   %convolution_49 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=convolution_49]
#   %arg315_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg315_1]
#   %arg316_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg316_1]
#   %arg317_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg317_1]
#   %arg318_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg318_1]
#   %unsqueeze_630 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg315_1, -1), kwargs = {})
#   %unsqueeze_631 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_630, -1), kwargs = {})
#   %sub_49 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_49, %unsqueeze_631), kwargs = {})
#   %add_193 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg316_1, 1e-05), kwargs = {})
#   %rsqrt_49 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_193,), kwargs = {})
#   %unsqueeze_632 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_49, -1), kwargs = {})
#   %unsqueeze_633 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_632, -1), kwargs = {})
#   %mul_149 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %unsqueeze_633), kwargs = {})
#   %unsqueeze_634 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg317_1, -1), kwargs = {})
#   %unsqueeze_635 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_634, -1), kwargs = {})
#   %mul_150 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_149, %unsqueeze_635), kwargs = {})
#   %unsqueeze_636 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg318_1, -1), kwargs = {})
#   %unsqueeze_637 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_636, -1), kwargs = {})
#   %add_194 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_150, %unsqueeze_637), kwargs = {})
#   return %add_194
triton_poi_fused__native_batch_norm_legit_no_training_72 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_72', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_72', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 150528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_72(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7s/c7s44sxpqvtbuswv3uj662xujwtimfcfkgk6t674rzwbylvr2syl.py
# Topologically Sorted Source Nodes: [input_152, input_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_152 => add_195, add_196, mul_151, mul_152, rsqrt_50, sub_50, unsqueeze_638, unsqueeze_639, unsqueeze_640, unsqueeze_641, unsqueeze_642, unsqueeze_643, unsqueeze_644, unsqueeze_645
#   input_153 => add_197, div_50, exp_50, neg_50
# Graph fragment:
#   %convolution_50 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=convolution_50]
#   %arg320_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg320_1]
#   %arg321_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg321_1]
#   %arg322_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg322_1]
#   %arg323_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg323_1]
#   %add_196 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_196]
#   %unsqueeze_638 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg320_1, -1), kwargs = {})
#   %unsqueeze_639 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_638, -1), kwargs = {})
#   %sub_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_50, %unsqueeze_639), kwargs = {})
#   %add_195 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg321_1, 1e-05), kwargs = {})
#   %rsqrt_50 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_195,), kwargs = {})
#   %unsqueeze_640 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_50, -1), kwargs = {})
#   %unsqueeze_641 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_640, -1), kwargs = {})
#   %mul_151 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_50, %unsqueeze_641), kwargs = {})
#   %unsqueeze_642 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg322_1, -1), kwargs = {})
#   %unsqueeze_643 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_642, -1), kwargs = {})
#   %mul_152 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_151, %unsqueeze_643), kwargs = {})
#   %unsqueeze_644 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg323_1, -1), kwargs = {})
#   %unsqueeze_645 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_644, -1), kwargs = {})
#   %add_196 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_152, %unsqueeze_645), kwargs = {})
#   %neg_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_196,), kwargs = {})
#   %exp_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_50,), kwargs = {})
#   %add_197 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_50, 1), kwargs = {})
#   %div_50 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_196, %add_197), kwargs = {})
#   return %add_196,%div_50
triton_poi_fused__native_batch_norm_legit_no_training_silu_73 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_73', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_73', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 903168}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_73(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/lg/clgvt4klezx6wekykl3duagf6ts7ff7stsa74dm4ito46gpemixm.py
# Topologically Sorted Source Nodes: [input_155, input_156, scale_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_155 => add_198, add_199, mul_153, mul_154, rsqrt_51, sub_51, unsqueeze_646, unsqueeze_647, unsqueeze_648, unsqueeze_649, unsqueeze_650, unsqueeze_651, unsqueeze_652, unsqueeze_653
#   input_156 => add_200, div_51, exp_51, neg_51
#   scale_85 => mean_17
# Graph fragment:
#   %convolution_51 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=convolution_51]
#   %arg325_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg325_1]
#   %arg326_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg327_1]
#   %arg328_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %add_199 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_199]
#   %unsqueeze_646 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg325_1, -1), kwargs = {})
#   %unsqueeze_647 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_646, -1), kwargs = {})
#   %sub_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_51, %unsqueeze_647), kwargs = {})
#   %add_198 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg326_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_198,), kwargs = {})
#   %unsqueeze_648 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_649 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_648, -1), kwargs = {})
#   %mul_153 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %unsqueeze_649), kwargs = {})
#   %unsqueeze_650 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg327_1, -1), kwargs = {})
#   %unsqueeze_651 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_650, -1), kwargs = {})
#   %mul_154 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_153, %unsqueeze_651), kwargs = {})
#   %unsqueeze_652 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg328_1, -1), kwargs = {})
#   %unsqueeze_653 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_652, -1), kwargs = {})
#   %add_199 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_154, %unsqueeze_653), kwargs = {})
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_199,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_200 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_199, %add_200), kwargs = {})
#   %mean_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_51, [-1, -2], True), kwargs = {})
#   return %add_199,%buf207
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 912384, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(in_out_ptr0 + (x0 + 1152*r0_1), tmp11, xmask)
    tl.store(out_ptr0 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kz/ckzegzrvd2ho4inlhyhc2jd6u3z2ay4paiqq5gwigo453bz6im6e.py
# Topologically Sorted Source Nodes: [input_156, scale_85, v_34, getitem_68, flatten_69, mul_51, y_68], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_69 => view_103
#   getitem_68 => unsqueeze_654
#   input_156 => add_200, div_51, exp_51, neg_51
#   mul_51 => mul_155
#   scale_85 => mean_17
#   v_34 => view_102
#   y_68 => sum_35
# Graph fragment:
#   %buf207 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1152, 1152]cuda:0" = PlaceHolder[target=buf207]
#   %arg329_1 : Tensor "f32[48, 1152, 1, 1][1152, 1, 1, 1]cuda:0" = PlaceHolder[target=arg329_1]
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_199,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_200 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_199, %add_200), kwargs = {})
#   %mean_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_51, [-1, -2], True), kwargs = {})
#   %view_102 : Tensor "f32[1, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_17, [1, 1152]), kwargs = {})
#   %unsqueeze_654 : Tensor "f32[1, 1, 1152][1152, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_102, 1), kwargs = {})
#   %view_103 : Tensor "f32[48, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg329_1, [48, 1152]), kwargs = {})
#   %mul_155 : Tensor "f32[1, 48, 1152][55296, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_654, %view_103), kwargs = {})
#   %sum_35 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_155, [-1]), kwargs = {})
#   return %sum_35
triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75 = async_compile.triton('triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 384, 'r0_': 225792}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 1152
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp6 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 1152*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 64.0, tl.float32)
        tmp2 = (tmp0 / tmp1)
        tmp4 = tmp2 * tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp7 = _tmp6 + tmp5
        _tmp6 = tl.where(r0_mask & xmask, tmp7, _tmp6)
    tmp6 = tl.sum(_tmp6, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rd/crdlu4jeb3m7ey2oemtdzynli246a3fshzcis6loff5jh5v7zyis.py
# Topologically Sorted Source Nodes: [y_69, scale_86, scale_87, mul_52, flatten_71, y_70], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_71 => view_106
#   mul_52 => mul_156, unsqueeze_663, unsqueeze_664, unsqueeze_665, view_107
#   scale_86 => unsqueeze_655, unsqueeze_656
#   scale_87 => add_202, div_52, exp_52, neg_52, squeeze_34, squeeze_35
#   y_69 => add_201
#   y_70 => sum_36
# Graph fragment:
#   %sum_35 : Tensor "f32[1, 48][48, 1]cuda:0" = PlaceHolder[target=sum_35]
#   %arg330_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg330_1]
#   %arg331_1 : Tensor "f32[1152, 48, 1, 1][48, 1, 1, 1]cuda:0" = PlaceHolder[target=arg331_1]
#   %add_201 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_35, %arg330_1), kwargs = {})
#   %unsqueeze_655 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_201, 2), kwargs = {})
#   %unsqueeze_656 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_655, 3), kwargs = {})
#   %neg_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_656,), kwargs = {})
#   %exp_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_52,), kwargs = {})
#   %add_202 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_52, 1), kwargs = {})
#   %div_52 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_656, %add_202), kwargs = {})
#   %squeeze_34 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_52, 3), kwargs = {})
#   %squeeze_35 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_34, 2), kwargs = {})
#   %unsqueeze_663 : Tensor "f32[1, 48, 1][48, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_35, 2), kwargs = {})
#   %unsqueeze_664 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_663, 3), kwargs = {})
#   %view_107 : Tensor "f32[1, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_664, [1, 48]), kwargs = {})
#   %unsqueeze_665 : Tensor "f32[1, 1, 48][48, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_107, 1), kwargs = {})
#   %view_106 : Tensor "f32[1152, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg331_1, [1152, 48]), kwargs = {})
#   %mul_156 : Tensor "f32[1, 1152, 48][55296, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_665, %view_106), kwargs = {})
#   %sum_36 : Tensor "f32[1, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_156, [-1]), kwargs = {})
#   return %sum_36
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 9216, 'r0_': 221568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1152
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
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr2 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c5/cc5ihik4dcwmvbttywxmyil6tqc2ieojammxxk5oplqazgyq3lcq.py
# Topologically Sorted Source Nodes: [input_156, y_71, scale_88, scale_89, input_157], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_156 => add_200, div_51, exp_51, neg_51
#   input_157 => mul_157
#   scale_88 => unsqueeze_666, unsqueeze_667
#   scale_89 => sigmoid_17
#   y_71 => add_203
# Graph fragment:
#   %sum_36 : Tensor "f32[1, 1152][1152, 1]cuda:0" = PlaceHolder[target=sum_36]
#   %arg332_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg332_1]
#   %add_199 : Tensor "f32[1, 1152, 8, 8][73728, 1, 9216, 1152]cuda:0" = PlaceHolder[target=add_199]
#   %neg_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_199,), kwargs = {})
#   %exp_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_51,), kwargs = {})
#   %add_200 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_51, 1), kwargs = {})
#   %div_51 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_199, %add_200), kwargs = {})
#   %add_203 : Tensor "f32[1, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_36, %arg332_1), kwargs = {})
#   %unsqueeze_666 : Tensor "f32[1, 1152, 1][1152, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_203, 2), kwargs = {})
#   %unsqueeze_667 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_666, 3), kwargs = {})
#   %sigmoid_17 : Tensor "f32[1, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_667,), kwargs = {})
#   %mul_157 : Tensor "f32[1, 1152, 8, 8][73728, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_17, %div_51), kwargs = {})
#   return %mul_157
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 893952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/er/cereoegyunpj5eqwgupiutc2m55rt346gp6jw7t2fmwjo3nigwgf.py
# Topologically Sorted Source Nodes: [input_159, result_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_159 => add_204, add_205, mul_158, mul_159, rsqrt_52, sub_52, unsqueeze_668, unsqueeze_669, unsqueeze_670, unsqueeze_671, unsqueeze_672, unsqueeze_673, unsqueeze_674, unsqueeze_675
#   result_11 => add_206
# Graph fragment:
#   %convolution_52 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=convolution_52]
#   %arg334_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg334_1]
#   %arg335_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg335_1]
#   %arg336_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg336_1]
#   %arg337_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg337_1]
#   %add_194 : Tensor "f32[1, 192, 8, 8][12288, 1, 1536, 192]cuda:0" = PlaceHolder[target=add_194]
#   %unsqueeze_668 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg334_1, -1), kwargs = {})
#   %unsqueeze_669 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_668, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_52, %unsqueeze_669), kwargs = {})
#   %add_204 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg335_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_204,), kwargs = {})
#   %unsqueeze_670 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_671 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_670, -1), kwargs = {})
#   %mul_158 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_671), kwargs = {})
#   %unsqueeze_672 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg336_1, -1), kwargs = {})
#   %unsqueeze_673 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_672, -1), kwargs = {})
#   %mul_159 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_158, %unsqueeze_673), kwargs = {})
#   %unsqueeze_674 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg337_1, -1), kwargs = {})
#   %unsqueeze_675 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_674, -1), kwargs = {})
#   %add_205 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_159, %unsqueeze_675), kwargs = {})
#   %add_206 : Tensor "f32[1, 192, 8, 8][12288, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_205, %add_194), kwargs = {})
#   return %add_206
triton_poi_fused__native_batch_norm_legit_no_training_add_78 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_78', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_78', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 199680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_78(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7v/c7vdr7qixompzri53d3eacg6ngxp6kxfamg2vh3vwrnfnrf57pqa.py
# Topologically Sorted Source Nodes: [input_195], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_195 => add_252, add_253, mul_194, mul_195, rsqrt_64, sub_64, unsqueeze_820, unsqueeze_821, unsqueeze_822, unsqueeze_823, unsqueeze_824, unsqueeze_825, unsqueeze_826, unsqueeze_827
# Graph fragment:
#   %convolution_64 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=convolution_64]
#   %arg410_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg410_1]
#   %arg411_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg411_1]
#   %arg412_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg412_1]
#   %arg413_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg413_1]
#   %unsqueeze_820 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg410_1, -1), kwargs = {})
#   %unsqueeze_821 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_820, -1), kwargs = {})
#   %sub_64 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_64, %unsqueeze_821), kwargs = {})
#   %add_252 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg411_1, 1e-05), kwargs = {})
#   %rsqrt_64 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_252,), kwargs = {})
#   %unsqueeze_822 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_64, -1), kwargs = {})
#   %unsqueeze_823 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_822, -1), kwargs = {})
#   %mul_194 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_64, %unsqueeze_823), kwargs = {})
#   %unsqueeze_824 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg412_1, -1), kwargs = {})
#   %unsqueeze_825 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_824, -1), kwargs = {})
#   %mul_195 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_194, %unsqueeze_825), kwargs = {})
#   %unsqueeze_826 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg413_1, -1), kwargs = {})
#   %unsqueeze_827 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_826, -1), kwargs = {})
#   %add_253 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_195, %unsqueeze_827), kwargs = {})
#   return %add_253
triton_poi_fused__native_batch_norm_legit_no_training_79 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_79', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_79', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 250880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_79(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/2y/c2yhqdkvullgadk3tf6bgptgvhcvow23pqek4imf2kbg3okfrtq4.py
# Topologically Sorted Source Nodes: [input_197, input_198], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_197 => add_254, add_255, mul_196, mul_197, rsqrt_65, sub_65, unsqueeze_828, unsqueeze_829, unsqueeze_830, unsqueeze_831, unsqueeze_832, unsqueeze_833, unsqueeze_834, unsqueeze_835
#   input_198 => add_256, div_65, exp_65, neg_65
# Graph fragment:
#   %convolution_65 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=convolution_65]
#   %arg415_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg415_1]
#   %arg416_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg416_1]
#   %arg417_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg417_1]
#   %arg418_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg418_1]
#   %add_255 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_255]
#   %unsqueeze_828 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg415_1, -1), kwargs = {})
#   %unsqueeze_829 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_828, -1), kwargs = {})
#   %sub_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_65, %unsqueeze_829), kwargs = {})
#   %add_254 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg416_1, 1e-05), kwargs = {})
#   %rsqrt_65 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_254,), kwargs = {})
#   %unsqueeze_830 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_65, -1), kwargs = {})
#   %unsqueeze_831 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_830, -1), kwargs = {})
#   %mul_196 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_831), kwargs = {})
#   %unsqueeze_832 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg417_1, -1), kwargs = {})
#   %unsqueeze_833 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_832, -1), kwargs = {})
#   %mul_197 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_196, %unsqueeze_833), kwargs = {})
#   %unsqueeze_834 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg418_1, -1), kwargs = {})
#   %unsqueeze_835 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_834, -1), kwargs = {})
#   %add_255 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_197, %unsqueeze_835), kwargs = {})
#   %neg_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_255,), kwargs = {})
#   %exp_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_65,), kwargs = {})
#   %add_256 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_65, 1), kwargs = {})
#   %div_65 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_255, %add_256), kwargs = {})
#   return %add_255,%div_65
triton_poi_fused__native_batch_norm_legit_no_training_silu_80 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_80', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_80', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1505280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_80(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/6k/c6kdcmuq6jq5pmgdxs762n3pqaajpimn65rpmr667b2mugqvhdbo.py
# Topologically Sorted Source Nodes: [input_200, input_201, scale_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_200 => add_257, add_258, mul_198, mul_199, rsqrt_66, sub_66, unsqueeze_836, unsqueeze_837, unsqueeze_838, unsqueeze_839, unsqueeze_840, unsqueeze_841, unsqueeze_842, unsqueeze_843
#   input_201 => add_259, div_66, exp_66, neg_66
#   scale_110 => mean_22
# Graph fragment:
#   %convolution_66 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=convolution_66]
#   %arg420_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg420_1]
#   %arg421_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg421_1]
#   %arg422_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg422_1]
#   %arg423_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg423_1]
#   %add_258 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_258]
#   %unsqueeze_836 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg420_1, -1), kwargs = {})
#   %unsqueeze_837 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_836, -1), kwargs = {})
#   %sub_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_66, %unsqueeze_837), kwargs = {})
#   %add_257 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg421_1, 1e-05), kwargs = {})
#   %rsqrt_66 : Tensor "f32[1920][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_257,), kwargs = {})
#   %unsqueeze_838 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_66, -1), kwargs = {})
#   %unsqueeze_839 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_838, -1), kwargs = {})
#   %mul_198 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_66, %unsqueeze_839), kwargs = {})
#   %unsqueeze_840 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg422_1, -1), kwargs = {})
#   %unsqueeze_841 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_840, -1), kwargs = {})
#   %mul_199 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_198, %unsqueeze_841), kwargs = {})
#   %unsqueeze_842 : Tensor "f32[1920, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg423_1, -1), kwargs = {})
#   %unsqueeze_843 : Tensor "f32[1920, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_842, -1), kwargs = {})
#   %add_258 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_199, %unsqueeze_843), kwargs = {})
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_258,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_259 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_258, %add_259), kwargs = {})
#   %mean_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_66, [-1, -2], True), kwargs = {})
#   return %add_258,%buf262
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_81 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_81', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_81', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1520640, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_81(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tl.store(in_out_ptr0 + (x0 + 1920*r0_1), tmp11, xmask)
    tl.store(out_ptr0 + (x0), tmp20, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xs/cxs2whh6ytr7ahlvhlucbwyhvjubfkkzef35e3kjbdqia7gxngoc.py
# Topologically Sorted Source Nodes: [input_201, scale_110, v_44, getitem_88, flatten_89, mul_66, y_88], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_89 => view_133
#   getitem_88 => unsqueeze_844
#   input_201 => add_259, div_66, exp_66, neg_66
#   mul_66 => mul_200
#   scale_110 => mean_22
#   v_44 => view_132
#   y_88 => sum_45
# Graph fragment:
#   %buf262 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1920, 1920]cuda:0" = PlaceHolder[target=buf262]
#   %arg424_1 : Tensor "f32[80, 1920, 1, 1][1920, 1, 1, 1]cuda:0" = PlaceHolder[target=arg424_1]
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_258,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_259 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_258, %add_259), kwargs = {})
#   %mean_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_66, [-1, -2], True), kwargs = {})
#   %view_132 : Tensor "f32[1, 1920][1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_22, [1, 1920]), kwargs = {})
#   %unsqueeze_844 : Tensor "f32[1, 1, 1920][1920, 1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_132, 1), kwargs = {})
#   %view_133 : Tensor "f32[80, 1920][1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg424_1, [80, 1920]), kwargs = {})
#   %mul_200 : Tensor "f32[1, 80, 1920][153600, 1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_844, %view_133), kwargs = {})
#   %sum_45 : Tensor "f32[1, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_200, [-1]), kwargs = {})
#   return %sum_45
triton_red_fused_mean_mul_silu_sum_unsqueeze_view_82 = async_compile.triton('triton_red_fused_mean_mul_silu_sum_unsqueeze_view_82', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_mul_silu_sum_unsqueeze_view_82', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 640, 'r0_': 622080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_mul_silu_sum_unsqueeze_view_82(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 80
    r0_numel = 1920
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    _tmp6 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr1 + (r0_1 + 1920*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 64.0, tl.float32)
        tmp2 = (tmp0 / tmp1)
        tmp4 = tmp2 * tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp7 = _tmp6 + tmp5
        _tmp6 = tl.where(r0_mask & xmask, tmp7, _tmp6)
    tmp6 = tl.sum(_tmp6, 1)[:, None]
    tl.store(out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ab/cabmmzn3qhrgnjznsa4jiur7wlsezbttq3scvn2m4npbqy7tvp5z.py
# Topologically Sorted Source Nodes: [y_89, scale_111, scale_112, mul_67, flatten_91, y_90], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_91 => view_136
#   mul_67 => mul_201, unsqueeze_853, unsqueeze_854, unsqueeze_855, view_137
#   scale_111 => unsqueeze_845, unsqueeze_846
#   scale_112 => add_261, div_67, exp_67, neg_67, squeeze_44, squeeze_45
#   y_89 => add_260
#   y_90 => sum_46
# Graph fragment:
#   %sum_45 : Tensor "f32[1, 80][80, 1]cuda:0" = PlaceHolder[target=sum_45]
#   %arg425_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg425_1]
#   %arg426_1 : Tensor "f32[1920, 80, 1, 1][80, 1, 1, 1]cuda:0" = PlaceHolder[target=arg426_1]
#   %add_260 : Tensor "f32[1, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_45, %arg425_1), kwargs = {})
#   %unsqueeze_845 : Tensor "f32[1, 80, 1][80, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_260, 2), kwargs = {})
#   %unsqueeze_846 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_845, 3), kwargs = {})
#   %neg_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%unsqueeze_846,), kwargs = {})
#   %exp_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_67,), kwargs = {})
#   %add_261 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_67, 1), kwargs = {})
#   %div_67 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_846, %add_261), kwargs = {})
#   %squeeze_44 : Tensor "f32[1, 80, 1][80, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%div_67, 3), kwargs = {})
#   %squeeze_45 : Tensor "f32[1, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_44, 2), kwargs = {})
#   %unsqueeze_853 : Tensor "f32[1, 80, 1][80, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_45, 2), kwargs = {})
#   %unsqueeze_854 : Tensor "f32[1, 80, 1, 1][80, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_853, 3), kwargs = {})
#   %view_137 : Tensor "f32[1, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_854, [1, 80]), kwargs = {})
#   %unsqueeze_855 : Tensor "f32[1, 1, 80][80, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_137, 1), kwargs = {})
#   %view_136 : Tensor "f32[1920, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg426_1, [1920, 80]), kwargs = {})
#   %mul_201 : Tensor "f32[1, 1920, 80][153600, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_855, %view_136), kwargs = {})
#   %sum_46 : Tensor "f32[1, 1920][1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_201, [-1]), kwargs = {})
#   return %sum_46
triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_83 = async_compile.triton('triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_83', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_83', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 15360, 'r0_': 615040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_83(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 80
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
    tmp8 = tl.load(in_ptr2 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1, 1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qg/cqg6bwnwhx3zh4gtuota3dja33ha2fltngafdhe2ntohrbt6e2zq.py
# Topologically Sorted Source Nodes: [input_201, y_91, scale_113, scale_114, input_202], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_201 => add_259, div_66, exp_66, neg_66
#   input_202 => mul_202
#   scale_113 => unsqueeze_856, unsqueeze_857
#   scale_114 => sigmoid_22
#   y_91 => add_262
# Graph fragment:
#   %sum_46 : Tensor "f32[1, 1920][1920, 1]cuda:0" = PlaceHolder[target=sum_46]
#   %arg427_1 : Tensor "f32[1920][1]cuda:0" = PlaceHolder[target=arg427_1]
#   %add_258 : Tensor "f32[1, 1920, 8, 8][122880, 1, 15360, 1920]cuda:0" = PlaceHolder[target=add_258]
#   %neg_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_258,), kwargs = {})
#   %exp_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_66,), kwargs = {})
#   %add_259 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_66, 1), kwargs = {})
#   %div_66 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_258, %add_259), kwargs = {})
#   %add_262 : Tensor "f32[1, 1920][1920, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_46, %arg427_1), kwargs = {})
#   %unsqueeze_856 : Tensor "f32[1, 1920, 1][1920, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_262, 2), kwargs = {})
#   %unsqueeze_857 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_856, 3), kwargs = {})
#   %sigmoid_22 : Tensor "f32[1, 1920, 1, 1][1920, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%unsqueeze_857,), kwargs = {})
#   %mul_202 : Tensor "f32[1, 1920, 8, 8][122880, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_22, %div_66), kwargs = {})
#   return %mul_202
triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_84 = async_compile.triton('triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_84', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_84', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1489920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_84(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/3f/c3fh5om7bxsin57sloi5uj4zrcddbgtrqiuy5rh6sytcln7yauz5.py
# Topologically Sorted Source Nodes: [input_204, result_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_204 => add_263, add_264, mul_203, mul_204, rsqrt_67, sub_67, unsqueeze_858, unsqueeze_859, unsqueeze_860, unsqueeze_861, unsqueeze_862, unsqueeze_863, unsqueeze_864, unsqueeze_865
#   result_15 => add_265
# Graph fragment:
#   %convolution_67 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=convolution_67]
#   %arg429_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg429_1]
#   %arg430_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg430_1]
#   %arg431_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg431_1]
#   %arg432_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg432_1]
#   %add_253 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=add_253]
#   %unsqueeze_858 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg429_1, -1), kwargs = {})
#   %unsqueeze_859 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_858, -1), kwargs = {})
#   %sub_67 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_67, %unsqueeze_859), kwargs = {})
#   %add_263 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg430_1, 1e-05), kwargs = {})
#   %rsqrt_67 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_263,), kwargs = {})
#   %unsqueeze_860 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_67, -1), kwargs = {})
#   %unsqueeze_861 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_860, -1), kwargs = {})
#   %mul_203 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_67, %unsqueeze_861), kwargs = {})
#   %unsqueeze_862 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg431_1, -1), kwargs = {})
#   %unsqueeze_863 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_862, -1), kwargs = {})
#   %mul_204 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_203, %unsqueeze_863), kwargs = {})
#   %unsqueeze_864 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg432_1, -1), kwargs = {})
#   %unsqueeze_865 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_864, -1), kwargs = {})
#   %add_264 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_204, %unsqueeze_865), kwargs = {})
#   %add_265 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_264, %add_253), kwargs = {})
#   return %add_265
triton_poi_fused__native_batch_norm_legit_no_training_add_85 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_85', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_85', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 332800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_85(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/mo/cmo4cxyui2kn2yis6vkz4kossrgwxjniw6dnspg2ohruqd3igldq.py
# Topologically Sorted Source Nodes: [input_206, input_207, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_206 => add_266, add_267, mul_205, mul_206, rsqrt_68, sub_68, unsqueeze_866, unsqueeze_867, unsqueeze_868, unsqueeze_869, unsqueeze_870, unsqueeze_871, unsqueeze_872, unsqueeze_873
#   input_207 => add_268, div_68, exp_68, neg_68
#   x => mean_23
# Graph fragment:
#   %convolution_68 : Tensor "f32[1, 1280, 8, 8][81920, 1, 10240, 1280]cuda:0" = PlaceHolder[target=convolution_68]
#   %arg434_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg434_1]
#   %arg435_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg435_1]
#   %arg436_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg436_1]
#   %arg437_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg437_1]
#   %add_267 : Tensor "f32[1, 1280, 8, 8][81920, 1, 10240, 1280]cuda:0" = PlaceHolder[target=add_267]
#   %buf270 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1280, 1280]cuda:0" = PlaceHolder[target=buf270]
#   %unsqueeze_866 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg434_1, -1), kwargs = {})
#   %unsqueeze_867 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_866, -1), kwargs = {})
#   %sub_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_68, %unsqueeze_867), kwargs = {})
#   %add_266 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg435_1, 1e-05), kwargs = {})
#   %rsqrt_68 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_266,), kwargs = {})
#   %unsqueeze_868 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_68, -1), kwargs = {})
#   %unsqueeze_869 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_868, -1), kwargs = {})
#   %mul_205 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_68, %unsqueeze_869), kwargs = {})
#   %unsqueeze_870 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg436_1, -1), kwargs = {})
#   %unsqueeze_871 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_870, -1), kwargs = {})
#   %mul_206 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_205, %unsqueeze_871), kwargs = {})
#   %unsqueeze_872 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg437_1, -1), kwargs = {})
#   %unsqueeze_873 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_872, -1), kwargs = {})
#   %add_267 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_206, %unsqueeze_873), kwargs = {})
#   %neg_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_267,), kwargs = {})
#   %exp_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_68,), kwargs = {})
#   %add_268 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_68, 1), kwargs = {})
#   %div_68 : Tensor "f32[1, 1280, 8, 8][81920, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_267, %add_268), kwargs = {})
#   %mean_23 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_68, [-1, -2], True), kwargs = {})
#   return %add_267,%buf270,%mean_23
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_86 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_86', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_86', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 358400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_86(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
            # Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_5.run(buf7, buf8, 32, 113, stream=raw_stream0)
            del buf7
            assert_size_stride(arg11_1, (8, 32, 1, 1), (32, 1, 1, 1), 'input')
            buf9 = empty_strided_cuda((1, 8), (8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_6, scale, v, getitem, flatten_1, mul, y], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_6.run(buf8, arg11_1, buf9, 8, 32, stream=raw_stream0)
            del arg11_1
            assert_size_stride_grouped((arg12_1, arg13_1), ((8, ), (32, 8, 1, 1)), ((1, ), (8, 1, 1, 1)), 'input')
            buf10 = reinterpret_tensor(buf8, (1, 32), (32, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [y_1, scale_1, scale_2, mul_1, flatten_3, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_7.run(buf9, arg12_1, arg13_1, buf10, 32, 8, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del buf9
            assert_size_stride(arg14_1, (32, ), (1, ), 'input')
            buf11 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_6, y_3, scale_3, scale_4, input_7], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_8.run(buf11, buf10, arg14_1, 460800, stream=raw_stream0)
            del arg14_1
            del buf10
            assert_size_stride(arg15_1, (16, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, y_3, scale_3, scale_4, input_7, input_8], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg15_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg15_1
            del buf11
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1, arg19_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf13 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_9.run(buf13, arg16_1, arg17_1, arg18_1, arg19_1, 230400, stream=raw_stream0)
            del arg16_1
            del arg17_1
            del arg18_1
            del arg19_1
            assert_size_stride(arg20_1, (16, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten.convolution]
            buf14 = extern_kernels.convolution(buf13, arg20_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=16, bias=None)
            assert_tensor_metadata(buf14, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg20_1
            assert_size_stride_grouped((arg21_1, arg22_1, arg23_1, arg24_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [input_11], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_9.run(buf15, arg21_1, arg22_1, arg23_1, arg24_1, 230400, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            buf16 = empty_strided_cuda((1, 16, 1, 1, 113), (1808, 1, 1808, 1808, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_10.run(buf15, buf16, 1808, 128, stream=raw_stream0)
            buf17 = empty_strided_cuda((1, 16, 1, 1), (16, 1, 16, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_12, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_11.run(buf16, buf17, 16, 113, stream=raw_stream0)
            del buf16
            assert_size_stride(arg25_1, (4, 16, 1, 1), (16, 1, 1, 1), 'input')
            buf18 = empty_strided_cuda((1, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_12, scale_5, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_12.run(buf17, arg25_1, buf18, 4, 16, stream=raw_stream0)
            del arg25_1
            assert_size_stride_grouped((arg26_1, arg27_1), ((4, ), (16, 4, 1, 1)), ((1, ), (4, 1, 1, 1)), 'input')
            buf19 = reinterpret_tensor(buf17, (1, 16), (16, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [y_5, scale_6, scale_7, mul_4, flatten_7, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_13.run(buf18, arg26_1, arg27_1, buf19, 16, stream=raw_stream0)
            del arg26_1
            del arg27_1
            del buf18
            assert_size_stride(arg28_1, (16, ), (1, ), 'input')
            buf20 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [input_12, y_7, scale_8, scale_9, input_13], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_14.run(buf20, buf19, arg28_1, 230400, stream=raw_stream0)
            del arg28_1
            del buf19
            assert_size_stride(arg29_1, (16, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12, y_7, scale_8, scale_9, input_13, input_14], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg29_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 16, 120, 120), (230400, 1, 1920, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg29_1
            del buf20
            assert_size_stride_grouped((arg30_1, arg31_1, arg32_1, arg33_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_15, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_15.run(buf22, arg30_1, arg31_1, arg32_1, arg33_1, buf13, 230400, stream=raw_stream0)
            del arg30_1
            del arg31_1
            del arg32_1
            del arg33_1
            del buf13
            assert_size_stride(arg34_1, (96, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, result, input_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg34_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf23, (1, 96, 120, 120), (1382400, 1, 11520, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg34_1
            del buf22
            assert_size_stride_grouped((arg35_1, arg36_1, arg37_1, arg38_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = buf23; del buf23  # reuse
            buf25 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_17, input_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_16.run(buf25, arg35_1, arg36_1, arg37_1, arg38_1, 1382400, stream=raw_stream0)
            del arg35_1
            del arg36_1
            del arg37_1
            del arg38_1
            assert_size_stride(arg39_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten.silu, aten.convolution]
            buf26 = extern_kernels.convolution(buf25, arg39_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf26, (1, 96, 60, 60), (345600, 1, 5760, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg39_1
            del buf25
            assert_size_stride_grouped((arg40_1, arg41_1, arg42_1, arg43_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = buf26; del buf26  # reuse
            # Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_17.run(buf27, arg40_1, arg41_1, arg42_1, arg43_1, 345600, stream=raw_stream0)
            del arg40_1
            del arg41_1
            del arg42_1
            del arg43_1
            buf28 = empty_strided_cuda((1, 96, 1, 1, 29), (2784, 1, 2784, 2784, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_18.run(buf27, buf28, 2784, 125, stream=raw_stream0)
            buf29 = empty_strided_cuda((1, 96, 1, 1), (96, 1, 96, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_19.run(buf28, buf29, 96, 29, stream=raw_stream0)
            del buf28
            assert_size_stride(arg44_1, (4, 96, 1, 1), (96, 1, 1, 1), 'input')
            buf30 = empty_strided_cuda((1, 4), (4, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, scale_10, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_20.run(buf29, arg44_1, buf30, 4, 96, stream=raw_stream0)
            del arg44_1
            assert_size_stride_grouped((arg45_1, arg46_1), ((4, ), (96, 4, 1, 1)), ((1, ), (4, 1, 1, 1)), 'input')
            buf31 = reinterpret_tensor(buf29, (1, 96), (96, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [y_9, scale_11, scale_12, mul_7, flatten_11, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_21.run(buf30, arg45_1, arg46_1, buf31, 96, stream=raw_stream0)
            del arg45_1
            del arg46_1
            del buf30
            assert_size_stride(arg47_1, (96, ), (1, ), 'input')
            buf32 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [input_21, y_11, scale_13, scale_14, input_22], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_22.run(buf32, buf31, arg47_1, 345600, stream=raw_stream0)
            del arg47_1
            del buf31
            assert_size_stride(arg48_1, (24, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, y_11, scale_13, scale_14, input_22, input_23], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf33 = extern_kernels.convolution(buf32, arg48_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf33, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg48_1
            del buf32
            assert_size_stride_grouped((arg49_1, arg50_1, arg51_1, arg52_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf34 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf34, arg49_1, arg50_1, arg51_1, arg52_1, 86400, stream=raw_stream0)
            del arg49_1
            del arg50_1
            del arg51_1
            del arg52_1
            assert_size_stride(arg53_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_25], Original ATen: [aten.convolution]
            buf35 = extern_kernels.convolution(buf34, arg53_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg53_1
            assert_size_stride_grouped((arg54_1, arg55_1, arg56_1, arg57_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf36 = buf35; del buf35  # reuse
            buf37 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [input_26, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_24.run(buf37, arg54_1, arg55_1, arg56_1, arg57_1, 518400, stream=raw_stream0)
            del arg54_1
            del arg55_1
            del arg56_1
            del arg57_1
            assert_size_stride(arg58_1, (144, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.silu, aten.convolution]
            buf38 = extern_kernels.convolution(buf37, arg58_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf38, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg58_1
            del buf37
            assert_size_stride_grouped((arg59_1, arg60_1, arg61_1, arg62_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_25.run(buf39, arg59_1, arg60_1, arg61_1, arg62_1, 518400, stream=raw_stream0)
            del arg59_1
            del arg60_1
            del arg61_1
            del arg62_1
            buf40 = empty_strided_cuda((1, 144, 1, 1, 29), (4176, 1, 4176, 4176, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_26.run(buf39, buf40, 4176, 125, stream=raw_stream0)
            buf41 = empty_strided_cuda((1, 144, 1, 1), (144, 1, 144, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_30, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_27.run(buf40, buf41, 144, 29, stream=raw_stream0)
            assert_size_stride(arg63_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            buf42 = empty_strided_cuda((1, 6), (6, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_30, scale_15, v_6, getitem_12, flatten_13, mul_9, y_12], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28.run(buf41, arg63_1, buf42, 6, 144, stream=raw_stream0)
            del arg63_1
            assert_size_stride_grouped((arg64_1, arg65_1), ((6, ), (144, 6, 1, 1)), ((1, ), (6, 1, 1, 1)), 'input')
            buf43 = reinterpret_tensor(buf41, (1, 144), (144, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [y_13, scale_16, scale_17, mul_10, flatten_15, y_14], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29.run(buf42, arg64_1, arg65_1, buf43, 144, stream=raw_stream0)
            del arg64_1
            del arg65_1
            assert_size_stride(arg66_1, (144, ), (1, ), 'input')
            buf44 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [input_30, y_15, scale_18, scale_19, input_31], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30.run(buf44, buf43, arg66_1, 518400, stream=raw_stream0)
            del arg66_1
            assert_size_stride(arg67_1, (24, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, y_15, scale_18, scale_19, input_31, input_32], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf45 = extern_kernels.convolution(buf44, arg67_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg67_1
            del buf44
            assert_size_stride_grouped((arg68_1, arg69_1, arg70_1, arg71_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf46 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [input_33, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_31.run(buf46, arg68_1, arg69_1, arg70_1, arg71_1, buf34, 86400, stream=raw_stream0)
            del arg68_1
            del arg69_1
            del arg70_1
            del arg71_1
            del buf34
            assert_size_stride(arg72_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_34], Original ATen: [aten.convolution]
            buf47 = extern_kernels.convolution(buf46, arg72_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf47, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg72_1
            assert_size_stride_grouped((arg73_1, arg74_1, arg75_1, arg76_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            buf49 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [input_35, input_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_24.run(buf49, arg73_1, arg74_1, arg75_1, arg76_1, 518400, stream=raw_stream0)
            del arg73_1
            del arg74_1
            del arg75_1
            del arg76_1
            assert_size_stride(arg77_1, (144, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_36, input_37], Original ATen: [aten.silu, aten.convolution]
            buf50 = extern_kernels.convolution(buf49, arg77_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf50, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            del buf49
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1, arg81_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf51 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_25.run(buf51, arg78_1, arg79_1, arg80_1, arg81_1, 518400, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            del arg81_1
            buf52 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_26.run(buf51, buf52, 4176, 125, stream=raw_stream0)
            buf53 = reinterpret_tensor(buf43, (1, 144, 1, 1), (144, 1, 144, 144), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_27.run(buf52, buf53, 144, 29, stream=raw_stream0)
            del buf52
            assert_size_stride(arg82_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            buf54 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [input_39, scale_20, v_8, getitem_16, flatten_17, mul_12, y_16], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_28.run(buf53, arg82_1, buf54, 6, 144, stream=raw_stream0)
            del arg82_1
            assert_size_stride_grouped((arg83_1, arg84_1), ((6, ), (144, 6, 1, 1)), ((1, ), (6, 1, 1, 1)), 'input')
            buf55 = reinterpret_tensor(buf53, (1, 144), (144, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [y_17, scale_21, scale_22, mul_13, flatten_19, y_18], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29.run(buf54, arg83_1, arg84_1, buf55, 144, stream=raw_stream0)
            del arg83_1
            del arg84_1
            assert_size_stride(arg85_1, (144, ), (1, ), 'input')
            buf56 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [input_39, y_19, scale_23, scale_24, input_40], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_30.run(buf56, buf55, arg85_1, 518400, stream=raw_stream0)
            del arg85_1
            assert_size_stride(arg86_1, (24, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, y_19, scale_23, scale_24, input_40, input_41], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf57 = extern_kernels.convolution(buf56, arg86_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf57, (1, 24, 60, 60), (86400, 1, 1440, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            del buf56
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1, arg90_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf58 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [input_42, result_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_31.run(buf58, arg87_1, arg88_1, arg89_1, arg90_1, buf46, 86400, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            del arg90_1
            del buf46
            assert_size_stride(arg91_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, result_2, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf59 = extern_kernels.convolution(buf58, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf59, (1, 144, 60, 60), (518400, 1, 8640, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf58
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf60 = buf59; del buf59  # reuse
            buf61 = buf60; del buf60  # reuse
            # Topologically Sorted Source Nodes: [input_44, input_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_24.run(buf61, arg92_1, arg93_1, arg94_1, arg95_1, 518400, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            assert_size_stride(arg96_1, (144, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45, input_46], Original ATen: [aten.silu, aten.convolution]
            buf62 = extern_kernels.convolution(buf61, arg96_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf62, (1, 144, 30, 30), (129600, 1, 4320, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            del buf61
            assert_size_stride_grouped((arg97_1, arg98_1, arg99_1, arg100_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf63 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [input_47], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_32.run(buf63, arg97_1, arg98_1, arg99_1, arg100_1, 129600, stream=raw_stream0)
            del arg100_1
            del arg97_1
            del arg98_1
            del arg99_1
            buf64 = empty_strided_cuda((1, 144, 1, 1, 8), (1152, 1, 1152, 1152, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_33.run(buf63, buf64, 1152, 113, stream=raw_stream0)
            buf65 = reinterpret_tensor(buf55, (1, 144, 1, 1), (144, 1, 144, 144), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [input_48, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_34.run(buf64, buf65, 144, 8, stream=raw_stream0)
            assert_size_stride(arg101_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            buf66 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_48, scale_25, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_35.run(buf65, arg101_1, buf66, 6, 144, stream=raw_stream0)
            del arg101_1
            assert_size_stride_grouped((arg102_1, arg103_1), ((6, ), (144, 6, 1, 1)), ((1, ), (6, 1, 1, 1)), 'input')
            buf67 = reinterpret_tensor(buf65, (1, 144), (144, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [y_21, scale_26, scale_27, mul_16, flatten_23, y_22], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_silu_squeeze_sum_unsqueeze_view_29.run(buf66, arg102_1, arg103_1, buf67, 144, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del buf66
            assert_size_stride(arg104_1, (144, ), (1, ), 'input')
            buf68 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [input_48, y_23, scale_28, scale_29, input_49], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_36.run(buf68, buf67, arg104_1, 129600, stream=raw_stream0)
            del arg104_1
            del buf67
            assert_size_stride(arg105_1, (40, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, y_23, scale_28, scale_29, input_49, input_50], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf69 = extern_kernels.convolution(buf68, arg105_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf69, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg105_1
            del buf68
            assert_size_stride_grouped((arg106_1, arg107_1, arg108_1, arg109_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_37.run(buf70, arg106_1, arg107_1, arg108_1, arg109_1, 36000, stream=raw_stream0)
            del arg106_1
            del arg107_1
            del arg108_1
            del arg109_1
            assert_size_stride(arg110_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_52], Original ATen: [aten.convolution]
            buf71 = extern_kernels.convolution(buf70, arg110_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf71, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg110_1
            assert_size_stride_grouped((arg111_1, arg112_1, arg113_1, arg114_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf72 = buf71; del buf71  # reuse
            buf73 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [input_53, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_38.run(buf73, arg111_1, arg112_1, arg113_1, arg114_1, 216000, stream=raw_stream0)
            del arg111_1
            del arg112_1
            del arg113_1
            del arg114_1
            assert_size_stride(arg115_1, (240, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten.silu, aten.convolution]
            buf74 = extern_kernels.convolution(buf73, arg115_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf74, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg115_1
            del buf73
            assert_size_stride_grouped((arg116_1, arg117_1, arg118_1, arg119_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf75 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [input_56], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_39.run(buf75, arg116_1, arg117_1, arg118_1, arg119_1, 216000, stream=raw_stream0)
            del arg116_1
            del arg117_1
            del arg118_1
            del arg119_1
            buf76 = empty_strided_cuda((1, 240, 1, 1, 8), (1920, 1, 1920, 1920, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_40.run(buf75, buf76, 1920, 113, stream=raw_stream0)
            buf77 = empty_strided_cuda((1, 240, 1, 1), (240, 1, 240, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_57, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_41.run(buf76, buf77, 240, 8, stream=raw_stream0)
            assert_size_stride(arg120_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            buf78 = empty_strided_cuda((1, 10), (10, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_57, scale_30, v_12, getitem_24, flatten_25, mul_18, y_24], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42.run(buf77, arg120_1, buf78, 10, 240, stream=raw_stream0)
            del arg120_1
            assert_size_stride_grouped((arg121_1, arg122_1), ((10, ), (240, 10, 1, 1)), ((1, ), (10, 1, 1, 1)), 'input')
            buf79 = reinterpret_tensor(buf77, (1, 240), (240, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [y_25, scale_31, scale_32, mul_19, flatten_27, y_26], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43.run(buf78, arg121_1, arg122_1, buf79, 240, 10, stream=raw_stream0)
            del arg121_1
            del arg122_1
            assert_size_stride(arg123_1, (240, ), (1, ), 'input')
            buf80 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [input_57, y_27, scale_33, scale_34, input_58], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44.run(buf80, buf79, arg123_1, 216000, stream=raw_stream0)
            del arg123_1
            assert_size_stride(arg124_1, (40, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57, y_27, scale_33, scale_34, input_58, input_59], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf81 = extern_kernels.convolution(buf80, arg124_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf81, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg124_1
            del buf80
            assert_size_stride_grouped((arg125_1, arg126_1, arg127_1, arg128_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf82 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_60, result_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_45.run(buf82, arg125_1, arg126_1, arg127_1, arg128_1, buf70, 36000, stream=raw_stream0)
            del arg125_1
            del arg126_1
            del arg127_1
            del arg128_1
            del buf70
            assert_size_stride(arg129_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_61], Original ATen: [aten.convolution]
            buf83 = extern_kernels.convolution(buf82, arg129_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf83, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg129_1
            assert_size_stride_grouped((arg130_1, arg131_1, arg132_1, arg133_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf84 = buf83; del buf83  # reuse
            buf85 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_38.run(buf85, arg130_1, arg131_1, arg132_1, arg133_1, 216000, stream=raw_stream0)
            del arg130_1
            del arg131_1
            del arg132_1
            del arg133_1
            assert_size_stride(arg134_1, (240, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_63, input_64], Original ATen: [aten.silu, aten.convolution]
            buf86 = extern_kernels.convolution(buf85, arg134_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf86, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg134_1
            del buf85
            assert_size_stride_grouped((arg135_1, arg136_1, arg137_1, arg138_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf87 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [input_65], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_39.run(buf87, arg135_1, arg136_1, arg137_1, arg138_1, 216000, stream=raw_stream0)
            del arg135_1
            del arg136_1
            del arg137_1
            del arg138_1
            buf88 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_40.run(buf87, buf88, 1920, 113, stream=raw_stream0)
            buf89 = reinterpret_tensor(buf79, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_41.run(buf88, buf89, 240, 8, stream=raw_stream0)
            assert_size_stride(arg139_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            buf90 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [input_66, scale_35, v_14, getitem_28, flatten_29, mul_21, y_28], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_42.run(buf89, arg139_1, buf90, 10, 240, stream=raw_stream0)
            del arg139_1
            assert_size_stride_grouped((arg140_1, arg141_1), ((10, ), (240, 10, 1, 1)), ((1, ), (10, 1, 1, 1)), 'input')
            buf91 = reinterpret_tensor(buf89, (1, 240), (240, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [y_29, scale_36, scale_37, mul_22, flatten_31, y_30], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43.run(buf90, arg140_1, arg141_1, buf91, 240, 10, stream=raw_stream0)
            del arg140_1
            del arg141_1
            assert_size_stride(arg142_1, (240, ), (1, ), 'input')
            buf92 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_66, y_31, scale_38, scale_39, input_67], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_44.run(buf92, buf91, arg142_1, 216000, stream=raw_stream0)
            del arg142_1
            assert_size_stride(arg143_1, (40, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66, y_31, scale_38, scale_39, input_67, input_68], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg143_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 40, 30, 30), (36000, 1, 1200, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg143_1
            del buf92
            assert_size_stride_grouped((arg144_1, arg145_1, arg146_1, arg147_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [input_69, result_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_45.run(buf94, arg144_1, arg145_1, arg146_1, arg147_1, buf82, 36000, stream=raw_stream0)
            del arg144_1
            del arg145_1
            del arg146_1
            del arg147_1
            del buf82
            assert_size_stride(arg148_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, result_4, input_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf95 = extern_kernels.convolution(buf94, arg148_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf95, (1, 240, 30, 30), (216000, 1, 7200, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg148_1
            del buf94
            assert_size_stride_grouped((arg149_1, arg150_1, arg151_1, arg152_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf96 = buf95; del buf95  # reuse
            buf97 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_38.run(buf97, arg149_1, arg150_1, arg151_1, arg152_1, 216000, stream=raw_stream0)
            del arg149_1
            del arg150_1
            del arg151_1
            del arg152_1
            assert_size_stride(arg153_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_72, input_73], Original ATen: [aten.silu, aten.convolution]
            buf98 = extern_kernels.convolution(buf97, arg153_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf98, (1, 240, 15, 15), (54000, 1, 3600, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg153_1
            del buf97
            assert_size_stride_grouped((arg154_1, arg155_1, arg156_1, arg157_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [input_74], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_46.run(buf99, arg154_1, arg155_1, arg156_1, arg157_1, 54000, stream=raw_stream0)
            del arg154_1
            del arg155_1
            del arg156_1
            del arg157_1
            buf100 = empty_strided_cuda((1, 240, 1, 1, 2), (480, 1, 480, 480, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_47.run(buf99, buf100, 480, 113, stream=raw_stream0)
            buf101 = reinterpret_tensor(buf91, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_75, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_48.run(buf100, buf101, 240, 2, stream=raw_stream0)
            assert_size_stride(arg158_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            buf102 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [input_75, scale_40, v_16, getitem_32, flatten_33, mul_24, y_32], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_49.run(buf101, arg158_1, buf102, 10, 240, stream=raw_stream0)
            del arg158_1
            assert_size_stride_grouped((arg159_1, arg160_1), ((10, ), (240, 10, 1, 1)), ((1, ), (10, 1, 1, 1)), 'input')
            buf103 = reinterpret_tensor(buf101, (1, 240), (240, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [y_33, scale_41, scale_42, mul_25, flatten_35, y_34], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_43.run(buf102, arg159_1, arg160_1, buf103, 240, 10, stream=raw_stream0)
            del arg159_1
            del arg160_1
            del buf102
            assert_size_stride(arg161_1, (240, ), (1, ), 'input')
            buf104 = buf99; del buf99  # reuse
            # Topologically Sorted Source Nodes: [input_75, y_35, scale_43, scale_44, input_76], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_50.run(buf104, buf103, arg161_1, 54000, stream=raw_stream0)
            del arg161_1
            del buf103
            assert_size_stride(arg162_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_75, y_35, scale_43, scale_44, input_76, input_77], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf105 = extern_kernels.convolution(buf104, arg162_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg162_1
            del buf104
            assert_size_stride_grouped((arg163_1, arg164_1, arg165_1, arg166_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf106 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_78], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_51.run(buf106, arg163_1, arg164_1, arg165_1, arg166_1, 18000, stream=raw_stream0)
            del arg163_1
            del arg164_1
            del arg165_1
            del arg166_1
            assert_size_stride(arg167_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_79], Original ATen: [aten.convolution]
            buf107 = extern_kernels.convolution(buf106, arg167_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg167_1
            assert_size_stride_grouped((arg168_1, arg169_1, arg170_1, arg171_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf108 = buf107; del buf107  # reuse
            buf109 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_80, input_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf109, arg168_1, arg169_1, arg170_1, arg171_1, 108000, stream=raw_stream0)
            del arg168_1
            del arg169_1
            del arg170_1
            del arg171_1
            assert_size_stride(arg172_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_81, input_82], Original ATen: [aten.silu, aten.convolution]
            buf110 = extern_kernels.convolution(buf109, arg172_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf110, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg172_1
            del buf109
            assert_size_stride_grouped((arg173_1, arg174_1, arg175_1, arg176_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf111 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf111, arg173_1, arg174_1, arg175_1, arg176_1, 108000, stream=raw_stream0)
            del arg173_1
            del arg174_1
            del arg175_1
            del arg176_1
            buf112 = empty_strided_cuda((1, 480, 1, 1, 2), (960, 1, 960, 960, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf111, buf112, 960, 113, stream=raw_stream0)
            buf113 = reinterpret_tensor(buf100, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [input_84, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf112, buf113, 480, 2, stream=raw_stream0)
            assert_size_stride(arg177_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            buf114 = empty_strided_cuda((1, 20), (20, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_84, scale_45, v_18, getitem_36, flatten_37, mul_27, y_36], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56.run(buf113, arg177_1, buf114, 20, 480, stream=raw_stream0)
            del arg177_1
            assert_size_stride_grouped((arg178_1, arg179_1), ((20, ), (480, 20, 1, 1)), ((1, ), (20, 1, 1, 1)), 'input')
            buf115 = reinterpret_tensor(buf113, (1, 480), (480, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [y_37, scale_46, scale_47, mul_28, flatten_39, y_38], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57.run(buf114, arg178_1, arg179_1, buf115, 480, 20, stream=raw_stream0)
            del arg178_1
            del arg179_1
            assert_size_stride(arg180_1, (480, ), (1, ), 'input')
            buf116 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [input_84, y_39, scale_48, scale_49, input_85], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58.run(buf116, buf115, arg180_1, 108000, stream=raw_stream0)
            del arg180_1
            assert_size_stride(arg181_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84, y_39, scale_48, scale_49, input_85, input_86], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf117 = extern_kernels.convolution(buf116, arg181_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf117, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg181_1
            del buf116
            assert_size_stride_grouped((arg182_1, arg183_1, arg184_1, arg185_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf118 = buf117; del buf117  # reuse
            # Topologically Sorted Source Nodes: [input_87, result_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_59.run(buf118, arg182_1, arg183_1, arg184_1, arg185_1, buf106, 18000, stream=raw_stream0)
            del arg182_1
            del arg183_1
            del arg184_1
            del arg185_1
            del buf106
            assert_size_stride(arg186_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten.convolution]
            buf119 = extern_kernels.convolution(buf118, arg186_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf119, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1, arg190_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf120 = buf119; del buf119  # reuse
            buf121 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [input_89, input_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf121, arg187_1, arg188_1, arg189_1, arg190_1, 108000, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            assert_size_stride(arg191_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_90, input_91], Original ATen: [aten.silu, aten.convolution]
            buf122 = extern_kernels.convolution(buf121, arg191_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf122, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg191_1
            del buf121
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1, arg195_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf123 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf123, arg192_1, arg193_1, arg194_1, arg195_1, 108000, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            buf124 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf123, buf124, 960, 113, stream=raw_stream0)
            buf125 = reinterpret_tensor(buf115, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf124, buf125, 480, 2, stream=raw_stream0)
            assert_size_stride(arg196_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            buf126 = buf114; del buf114  # reuse
            # Topologically Sorted Source Nodes: [input_93, scale_50, v_20, getitem_40, flatten_41, mul_30, y_40], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56.run(buf125, arg196_1, buf126, 20, 480, stream=raw_stream0)
            del arg196_1
            assert_size_stride_grouped((arg197_1, arg198_1), ((20, ), (480, 20, 1, 1)), ((1, ), (20, 1, 1, 1)), 'input')
            buf127 = reinterpret_tensor(buf125, (1, 480), (480, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [y_41, scale_51, scale_52, mul_31, flatten_43, y_42], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57.run(buf126, arg197_1, arg198_1, buf127, 480, 20, stream=raw_stream0)
            del arg197_1
            del arg198_1
            assert_size_stride(arg199_1, (480, ), (1, ), 'input')
            buf128 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_93, y_43, scale_53, scale_54, input_94], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58.run(buf128, buf127, arg199_1, 108000, stream=raw_stream0)
            del arg199_1
            assert_size_stride(arg200_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93, y_43, scale_53, scale_54, input_94, input_95], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf129 = extern_kernels.convolution(buf128, arg200_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf129, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg200_1
            del buf128
            assert_size_stride_grouped((arg201_1, arg202_1, arg203_1, arg204_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf130 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_96, result_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_59.run(buf130, arg201_1, arg202_1, arg203_1, arg204_1, buf118, 18000, stream=raw_stream0)
            del arg201_1
            del arg202_1
            del arg203_1
            del arg204_1
            del buf118
            assert_size_stride(arg205_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten.convolution]
            buf131 = extern_kernels.convolution(buf130, arg205_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf131, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg205_1
            assert_size_stride_grouped((arg206_1, arg207_1, arg208_1, arg209_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            buf133 = buf132; del buf132  # reuse
            # Topologically Sorted Source Nodes: [input_98, input_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf133, arg206_1, arg207_1, arg208_1, arg209_1, 108000, stream=raw_stream0)
            del arg206_1
            del arg207_1
            del arg208_1
            del arg209_1
            assert_size_stride(arg210_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_99, input_100], Original ATen: [aten.silu, aten.convolution]
            buf134 = extern_kernels.convolution(buf133, arg210_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf134, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg210_1
            del buf133
            assert_size_stride_grouped((arg211_1, arg212_1, arg213_1, arg214_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf135 = buf134; del buf134  # reuse
            # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf135, arg211_1, arg212_1, arg213_1, arg214_1, 108000, stream=raw_stream0)
            del arg211_1
            del arg212_1
            del arg213_1
            del arg214_1
            buf136 = buf124; del buf124  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf135, buf136, 960, 113, stream=raw_stream0)
            buf137 = reinterpret_tensor(buf127, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf136, buf137, 480, 2, stream=raw_stream0)
            assert_size_stride(arg215_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            buf138 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [input_102, scale_55, v_22, getitem_44, flatten_45, mul_33, y_44], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56.run(buf137, arg215_1, buf138, 20, 480, stream=raw_stream0)
            del arg215_1
            assert_size_stride_grouped((arg216_1, arg217_1), ((20, ), (480, 20, 1, 1)), ((1, ), (20, 1, 1, 1)), 'input')
            buf139 = reinterpret_tensor(buf137, (1, 480), (480, 1), 0); del buf137  # reuse
            # Topologically Sorted Source Nodes: [y_45, scale_56, scale_57, mul_34, flatten_47, y_46], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57.run(buf138, arg216_1, arg217_1, buf139, 480, 20, stream=raw_stream0)
            del arg216_1
            del arg217_1
            assert_size_stride(arg218_1, (480, ), (1, ), 'input')
            buf140 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [input_102, y_47, scale_58, scale_59, input_103], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58.run(buf140, buf139, arg218_1, 108000, stream=raw_stream0)
            del arg218_1
            assert_size_stride(arg219_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102, y_47, scale_58, scale_59, input_103, input_104], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf141 = extern_kernels.convolution(buf140, arg219_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf141, (1, 80, 15, 15), (18000, 1, 1200, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg219_1
            del buf140
            assert_size_stride_grouped((arg220_1, arg221_1, arg222_1, arg223_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf142 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [input_105, result_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_59.run(buf142, arg220_1, arg221_1, arg222_1, arg223_1, buf130, 18000, stream=raw_stream0)
            del arg220_1
            del arg221_1
            del arg222_1
            del arg223_1
            del buf130
            assert_size_stride(arg224_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, result_7, input_106], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf143 = extern_kernels.convolution(buf142, arg224_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf143, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg224_1
            del buf142
            assert_size_stride_grouped((arg225_1, arg226_1, arg227_1, arg228_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf144 = buf143; del buf143  # reuse
            buf145 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [input_107, input_108], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_52.run(buf145, arg225_1, arg226_1, arg227_1, arg228_1, 108000, stream=raw_stream0)
            del arg225_1
            del arg226_1
            del arg227_1
            del arg228_1
            assert_size_stride(arg229_1, (480, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_108, input_109], Original ATen: [aten.silu, aten.convolution]
            buf146 = extern_kernels.convolution(buf145, arg229_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf146, (1, 480, 15, 15), (108000, 1, 7200, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg229_1
            del buf145
            assert_size_stride_grouped((arg230_1, arg231_1, arg232_1, arg233_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf147 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_53.run(buf147, arg230_1, arg231_1, arg232_1, arg233_1, 108000, stream=raw_stream0)
            del arg230_1
            del arg231_1
            del arg232_1
            del arg233_1
            buf148 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_54.run(buf147, buf148, 960, 113, stream=raw_stream0)
            buf149 = reinterpret_tensor(buf139, (1, 480, 1, 1), (480, 1, 480, 480), 0); del buf139  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_55.run(buf148, buf149, 480, 2, stream=raw_stream0)
            del buf148
            assert_size_stride(arg234_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            buf150 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [input_111, scale_60, v_24, getitem_48, flatten_49, mul_36, y_48], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_56.run(buf149, arg234_1, buf150, 20, 480, stream=raw_stream0)
            del arg234_1
            assert_size_stride_grouped((arg235_1, arg236_1), ((20, ), (480, 20, 1, 1)), ((1, ), (20, 1, 1, 1)), 'input')
            buf151 = reinterpret_tensor(buf149, (1, 480), (480, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [y_49, scale_61, scale_62, mul_37, flatten_51, y_50], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_57.run(buf150, arg235_1, arg236_1, buf151, 480, 20, stream=raw_stream0)
            del arg235_1
            del arg236_1
            del buf150
            assert_size_stride(arg237_1, (480, ), (1, ), 'input')
            buf152 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [input_111, y_51, scale_63, scale_64, input_112], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_58.run(buf152, buf151, arg237_1, 108000, stream=raw_stream0)
            del arg237_1
            del buf151
            assert_size_stride(arg238_1, (112, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111, y_51, scale_63, scale_64, input_112, input_113], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf153 = extern_kernels.convolution(buf152, arg238_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf153, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg238_1
            del buf152
            assert_size_stride_grouped((arg239_1, arg240_1, arg241_1, arg242_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf154 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [input_114], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_60.run(buf154, arg239_1, arg240_1, arg241_1, arg242_1, 25200, stream=raw_stream0)
            del arg239_1
            del arg240_1
            del arg241_1
            del arg242_1
            assert_size_stride(arg243_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_115], Original ATen: [aten.convolution]
            buf155 = extern_kernels.convolution(buf154, arg243_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf155, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg243_1
            assert_size_stride_grouped((arg244_1, arg245_1, arg246_1, arg247_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf156 = buf155; del buf155  # reuse
            buf157 = buf156; del buf156  # reuse
            # Topologically Sorted Source Nodes: [input_116, input_117], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_61.run(buf157, arg244_1, arg245_1, arg246_1, arg247_1, 151200, stream=raw_stream0)
            del arg244_1
            del arg245_1
            del arg246_1
            del arg247_1
            assert_size_stride(arg248_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_117, input_118], Original ATen: [aten.silu, aten.convolution]
            buf158 = extern_kernels.convolution(buf157, arg248_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf158, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg248_1
            del buf157
            assert_size_stride_grouped((arg249_1, arg250_1, arg251_1, arg252_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf159 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [input_119], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_62.run(buf159, arg249_1, arg250_1, arg251_1, arg252_1, 151200, stream=raw_stream0)
            del arg249_1
            del arg250_1
            del arg251_1
            del arg252_1
            buf160 = empty_strided_cuda((1, 672, 1, 1, 2), (1344, 1, 1344, 1344, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_63.run(buf159, buf160, 1344, 113, stream=raw_stream0)
            buf161 = empty_strided_cuda((1, 672, 1, 1), (672, 1, 672, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_120, scale_65], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_64.run(buf160, buf161, 672, 2, stream=raw_stream0)
            assert_size_stride(arg253_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            buf162 = empty_strided_cuda((1, 28), (28, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_120, scale_65, v_26, getitem_52, flatten_53, mul_39, y_52], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65.run(buf161, arg253_1, buf162, 28, 672, stream=raw_stream0)
            del arg253_1
            assert_size_stride_grouped((arg254_1, arg255_1), ((28, ), (672, 28, 1, 1)), ((1, ), (28, 1, 1, 1)), 'input')
            buf163 = reinterpret_tensor(buf161, (1, 672), (672, 1), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [y_53, scale_66, scale_67, mul_40, flatten_55, y_54], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66.run(buf162, arg254_1, arg255_1, buf163, 672, 28, stream=raw_stream0)
            del arg254_1
            del arg255_1
            assert_size_stride(arg256_1, (672, ), (1, ), 'input')
            buf164 = buf159; del buf159  # reuse
            # Topologically Sorted Source Nodes: [input_120, y_55, scale_68, scale_69, input_121], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67.run(buf164, buf163, arg256_1, 151200, stream=raw_stream0)
            del arg256_1
            assert_size_stride(arg257_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120, y_55, scale_68, scale_69, input_121, input_122], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf165 = extern_kernels.convolution(buf164, arg257_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf165, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg257_1
            del buf164
            assert_size_stride_grouped((arg258_1, arg259_1, arg260_1, arg261_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf166 = buf165; del buf165  # reuse
            # Topologically Sorted Source Nodes: [input_123, result_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf166, arg258_1, arg259_1, arg260_1, arg261_1, buf154, 25200, stream=raw_stream0)
            del arg258_1
            del arg259_1
            del arg260_1
            del arg261_1
            del buf154
            assert_size_stride(arg262_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_124], Original ATen: [aten.convolution]
            buf167 = extern_kernels.convolution(buf166, arg262_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf167, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg262_1
            assert_size_stride_grouped((arg263_1, arg264_1, arg265_1, arg266_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf168 = buf167; del buf167  # reuse
            buf169 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [input_125, input_126], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_61.run(buf169, arg263_1, arg264_1, arg265_1, arg266_1, 151200, stream=raw_stream0)
            del arg263_1
            del arg264_1
            del arg265_1
            del arg266_1
            assert_size_stride(arg267_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_126, input_127], Original ATen: [aten.silu, aten.convolution]
            buf170 = extern_kernels.convolution(buf169, arg267_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf170, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg267_1
            del buf169
            assert_size_stride_grouped((arg268_1, arg269_1, arg270_1, arg271_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf171 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [input_128], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_62.run(buf171, arg268_1, arg269_1, arg270_1, arg271_1, 151200, stream=raw_stream0)
            del arg268_1
            del arg269_1
            del arg270_1
            del arg271_1
            buf172 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_63.run(buf171, buf172, 1344, 113, stream=raw_stream0)
            buf173 = reinterpret_tensor(buf163, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_64.run(buf172, buf173, 672, 2, stream=raw_stream0)
            assert_size_stride(arg272_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            buf174 = buf162; del buf162  # reuse
            # Topologically Sorted Source Nodes: [input_129, scale_70, v_28, getitem_56, flatten_57, mul_42, y_56], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65.run(buf173, arg272_1, buf174, 28, 672, stream=raw_stream0)
            del arg272_1
            assert_size_stride_grouped((arg273_1, arg274_1), ((28, ), (672, 28, 1, 1)), ((1, ), (28, 1, 1, 1)), 'input')
            buf175 = reinterpret_tensor(buf173, (1, 672), (672, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [y_57, scale_71, scale_72, mul_43, flatten_59, y_58], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66.run(buf174, arg273_1, arg274_1, buf175, 672, 28, stream=raw_stream0)
            del arg273_1
            del arg274_1
            assert_size_stride(arg275_1, (672, ), (1, ), 'input')
            buf176 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [input_129, y_59, scale_73, scale_74, input_130], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67.run(buf176, buf175, arg275_1, 151200, stream=raw_stream0)
            del arg275_1
            assert_size_stride(arg276_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129, y_59, scale_73, scale_74, input_130, input_131], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf177 = extern_kernels.convolution(buf176, arg276_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf177, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg276_1
            del buf176
            assert_size_stride_grouped((arg277_1, arg278_1, arg279_1, arg280_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf178 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [input_132, result_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf178, arg277_1, arg278_1, arg279_1, arg280_1, buf166, 25200, stream=raw_stream0)
            del arg277_1
            del arg278_1
            del arg279_1
            del arg280_1
            del buf166
            assert_size_stride(arg281_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_133], Original ATen: [aten.convolution]
            buf179 = extern_kernels.convolution(buf178, arg281_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf179, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg281_1
            assert_size_stride_grouped((arg282_1, arg283_1, arg284_1, arg285_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf180 = buf179; del buf179  # reuse
            buf181 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_61.run(buf181, arg282_1, arg283_1, arg284_1, arg285_1, 151200, stream=raw_stream0)
            del arg282_1
            del arg283_1
            del arg284_1
            del arg285_1
            assert_size_stride(arg286_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_135, input_136], Original ATen: [aten.silu, aten.convolution]
            buf182 = extern_kernels.convolution(buf181, arg286_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf182, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg286_1
            del buf181
            assert_size_stride_grouped((arg287_1, arg288_1, arg289_1, arg290_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf183 = buf182; del buf182  # reuse
            # Topologically Sorted Source Nodes: [input_137], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_62.run(buf183, arg287_1, arg288_1, arg289_1, arg290_1, 151200, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg290_1
            buf184 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_63.run(buf183, buf184, 1344, 113, stream=raw_stream0)
            buf185 = reinterpret_tensor(buf175, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_64.run(buf184, buf185, 672, 2, stream=raw_stream0)
            del buf184
            assert_size_stride(arg291_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            buf186 = buf174; del buf174  # reuse
            # Topologically Sorted Source Nodes: [input_138, scale_75, v_30, getitem_60, flatten_61, mul_45, y_60], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_65.run(buf185, arg291_1, buf186, 28, 672, stream=raw_stream0)
            del arg291_1
            assert_size_stride_grouped((arg292_1, arg293_1), ((28, ), (672, 28, 1, 1)), ((1, ), (28, 1, 1, 1)), 'input')
            buf187 = reinterpret_tensor(buf185, (1, 672), (672, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [y_61, scale_76, scale_77, mul_46, flatten_63, y_62], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66.run(buf186, arg292_1, arg293_1, buf187, 672, 28, stream=raw_stream0)
            del arg292_1
            del arg293_1
            assert_size_stride(arg294_1, (672, ), (1, ), 'input')
            buf188 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [input_138, y_63, scale_78, scale_79, input_139], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_67.run(buf188, buf187, arg294_1, 151200, stream=raw_stream0)
            del arg294_1
            assert_size_stride(arg295_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138, y_63, scale_78, scale_79, input_139, input_140], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf189 = extern_kernels.convolution(buf188, arg295_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf189, (1, 112, 15, 15), (25200, 1, 1680, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg295_1
            del buf188
            assert_size_stride_grouped((arg296_1, arg297_1, arg298_1, arg299_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf190 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_141, result_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf190, arg296_1, arg297_1, arg298_1, arg299_1, buf178, 25200, stream=raw_stream0)
            del arg296_1
            del arg297_1
            del arg298_1
            del arg299_1
            del buf178
            assert_size_stride(arg300_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141, result_10, input_142], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf191 = extern_kernels.convolution(buf190, arg300_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf191, (1, 672, 15, 15), (151200, 1, 10080, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg300_1
            del buf190
            assert_size_stride_grouped((arg301_1, arg302_1, arg303_1, arg304_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf192 = buf191; del buf191  # reuse
            buf193 = buf192; del buf192  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_61.run(buf193, arg301_1, arg302_1, arg303_1, arg304_1, 151200, stream=raw_stream0)
            del arg301_1
            del arg302_1
            del arg303_1
            del arg304_1
            assert_size_stride(arg305_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_144, input_145], Original ATen: [aten.silu, aten.convolution]
            buf194 = extern_kernels.convolution(buf193, arg305_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf194, (1, 672, 8, 8), (43008, 1, 5376, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg305_1
            del buf193
            assert_size_stride_grouped((arg306_1, arg307_1, arg308_1, arg309_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf195 = buf194; del buf194  # reuse
            buf196 = reinterpret_tensor(buf187, (1, 672, 1, 1), (672, 1, 672, 672), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147, scale_80], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_69.run(buf195, arg306_1, arg307_1, arg308_1, arg309_1, buf196, 672, 64, stream=raw_stream0)
            del arg306_1
            del arg307_1
            del arg308_1
            del arg309_1
            assert_size_stride(arg310_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            buf197 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_147, scale_80, v_32, getitem_64, flatten_65, mul_48, y_64], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_silu_sum_unsqueeze_view_70.run(buf196, arg310_1, buf197, 28, 672, stream=raw_stream0)
            del arg310_1
            assert_size_stride_grouped((arg311_1, arg312_1), ((28, ), (672, 28, 1, 1)), ((1, ), (28, 1, 1, 1)), 'input')
            buf198 = reinterpret_tensor(buf196, (1, 672), (672, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [y_65, scale_81, scale_82, mul_49, flatten_67, y_66], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_66.run(buf197, arg311_1, arg312_1, buf198, 672, 28, stream=raw_stream0)
            del arg311_1
            del arg312_1
            del buf197
            assert_size_stride(arg313_1, (672, ), (1, ), 'input')
            buf199 = buf195; del buf195  # reuse
            # Topologically Sorted Source Nodes: [input_147, y_67, scale_83, scale_84, input_148], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_71.run(buf199, buf198, arg313_1, 43008, stream=raw_stream0)
            del arg313_1
            del buf198
            assert_size_stride(arg314_1, (192, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147, y_67, scale_83, scale_84, input_148, input_149], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf200 = extern_kernels.convolution(buf199, arg314_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf200, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg314_1
            del buf199
            assert_size_stride_grouped((arg315_1, arg316_1, arg317_1, arg318_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf201 = buf200; del buf200  # reuse
            # Topologically Sorted Source Nodes: [input_150], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_72.run(buf201, arg315_1, arg316_1, arg317_1, arg318_1, 12288, stream=raw_stream0)
            del arg315_1
            del arg316_1
            del arg317_1
            del arg318_1
            assert_size_stride(arg319_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_151], Original ATen: [aten.convolution]
            buf202 = extern_kernels.convolution(buf201, arg319_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf202, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg319_1
            assert_size_stride_grouped((arg320_1, arg321_1, arg322_1, arg323_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf203 = buf202; del buf202  # reuse
            buf204 = buf203; del buf203  # reuse
            # Topologically Sorted Source Nodes: [input_152, input_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_73.run(buf204, arg320_1, arg321_1, arg322_1, arg323_1, 73728, stream=raw_stream0)
            del arg320_1
            del arg321_1
            del arg322_1
            del arg323_1
            assert_size_stride(arg324_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_153, input_154], Original ATen: [aten.silu, aten.convolution]
            buf205 = extern_kernels.convolution(buf204, arg324_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf205, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg324_1
            del buf204
            assert_size_stride_grouped((arg325_1, arg326_1, arg327_1, arg328_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf206 = buf205; del buf205  # reuse
            buf207 = reinterpret_tensor(buf64, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [input_155, input_156, scale_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74.run(buf206, arg325_1, arg326_1, arg327_1, arg328_1, buf207, 1152, 64, stream=raw_stream0)
            del arg325_1
            del arg326_1
            del arg327_1
            del arg328_1
            assert_size_stride(arg329_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            buf208 = empty_strided_cuda((1, 48), (48, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_156, scale_85, v_34, getitem_68, flatten_69, mul_51, y_68], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75.run(buf207, arg329_1, buf208, 48, 1152, stream=raw_stream0)
            del arg329_1
            assert_size_stride_grouped((arg330_1, arg331_1), ((48, ), (1152, 48, 1, 1)), ((1, ), (48, 1, 1, 1)), 'input')
            buf209 = reinterpret_tensor(buf207, (1, 1152), (1152, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [y_69, scale_86, scale_87, mul_52, flatten_71, y_70], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76.run(buf208, arg330_1, arg331_1, buf209, 1152, 48, stream=raw_stream0)
            del arg330_1
            del arg331_1
            assert_size_stride(arg332_1, (1152, ), (1, ), 'input')
            buf210 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [input_156, y_71, scale_88, scale_89, input_157], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77.run(buf210, buf209, arg332_1, 73728, stream=raw_stream0)
            del arg332_1
            assert_size_stride(arg333_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156, y_71, scale_88, scale_89, input_157, input_158], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf211 = extern_kernels.convolution(buf210, arg333_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf211, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg333_1
            del buf210
            assert_size_stride_grouped((arg334_1, arg335_1, arg336_1, arg337_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf212 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [input_159, result_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_78.run(buf212, arg334_1, arg335_1, arg336_1, arg337_1, buf201, 12288, stream=raw_stream0)
            del arg334_1
            del arg335_1
            del arg336_1
            del arg337_1
            del buf201
            assert_size_stride(arg338_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_160], Original ATen: [aten.convolution]
            buf213 = extern_kernels.convolution(buf212, arg338_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf213, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg338_1
            assert_size_stride_grouped((arg339_1, arg340_1, arg341_1, arg342_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf214 = buf213; del buf213  # reuse
            buf215 = buf214; del buf214  # reuse
            # Topologically Sorted Source Nodes: [input_161, input_162], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_73.run(buf215, arg339_1, arg340_1, arg341_1, arg342_1, 73728, stream=raw_stream0)
            del arg339_1
            del arg340_1
            del arg341_1
            del arg342_1
            assert_size_stride(arg343_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_162, input_163], Original ATen: [aten.silu, aten.convolution]
            buf216 = extern_kernels.convolution(buf215, arg343_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf216, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg343_1
            del buf215
            assert_size_stride_grouped((arg344_1, arg345_1, arg346_1, arg347_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf217 = buf216; del buf216  # reuse
            buf218 = reinterpret_tensor(buf209, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [input_164, input_165, scale_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74.run(buf217, arg344_1, arg345_1, arg346_1, arg347_1, buf218, 1152, 64, stream=raw_stream0)
            del arg344_1
            del arg345_1
            del arg346_1
            del arg347_1
            assert_size_stride(arg348_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            buf219 = buf208; del buf208  # reuse
            # Topologically Sorted Source Nodes: [input_165, scale_90, v_36, getitem_72, flatten_73, mul_54, y_72], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75.run(buf218, arg348_1, buf219, 48, 1152, stream=raw_stream0)
            del arg348_1
            assert_size_stride_grouped((arg349_1, arg350_1), ((48, ), (1152, 48, 1, 1)), ((1, ), (48, 1, 1, 1)), 'input')
            buf220 = reinterpret_tensor(buf218, (1, 1152), (1152, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [y_73, scale_91, scale_92, mul_55, flatten_75, y_74], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76.run(buf219, arg349_1, arg350_1, buf220, 1152, 48, stream=raw_stream0)
            del arg349_1
            del arg350_1
            assert_size_stride(arg351_1, (1152, ), (1, ), 'input')
            buf221 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [input_165, y_75, scale_93, scale_94, input_166], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77.run(buf221, buf220, arg351_1, 73728, stream=raw_stream0)
            del arg351_1
            assert_size_stride(arg352_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_165, y_75, scale_93, scale_94, input_166, input_167], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf222 = extern_kernels.convolution(buf221, arg352_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf222, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg352_1
            del buf221
            assert_size_stride_grouped((arg353_1, arg354_1, arg355_1, arg356_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf223 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [input_168, result_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_78.run(buf223, arg353_1, arg354_1, arg355_1, arg356_1, buf212, 12288, stream=raw_stream0)
            del arg353_1
            del arg354_1
            del arg355_1
            del arg356_1
            del buf212
            assert_size_stride(arg357_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_169], Original ATen: [aten.convolution]
            buf224 = extern_kernels.convolution(buf223, arg357_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf224, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg357_1
            assert_size_stride_grouped((arg358_1, arg359_1, arg360_1, arg361_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf225 = buf224; del buf224  # reuse
            buf226 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [input_170, input_171], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_73.run(buf226, arg358_1, arg359_1, arg360_1, arg361_1, 73728, stream=raw_stream0)
            del arg358_1
            del arg359_1
            del arg360_1
            del arg361_1
            assert_size_stride(arg362_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_171, input_172], Original ATen: [aten.silu, aten.convolution]
            buf227 = extern_kernels.convolution(buf226, arg362_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf227, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg362_1
            del buf226
            assert_size_stride_grouped((arg363_1, arg364_1, arg365_1, arg366_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf228 = buf227; del buf227  # reuse
            buf229 = reinterpret_tensor(buf220, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [input_173, input_174, scale_95], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74.run(buf228, arg363_1, arg364_1, arg365_1, arg366_1, buf229, 1152, 64, stream=raw_stream0)
            del arg363_1
            del arg364_1
            del arg365_1
            del arg366_1
            assert_size_stride(arg367_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            buf230 = buf219; del buf219  # reuse
            # Topologically Sorted Source Nodes: [input_174, scale_95, v_38, getitem_76, flatten_77, mul_57, y_76], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75.run(buf229, arg367_1, buf230, 48, 1152, stream=raw_stream0)
            del arg367_1
            assert_size_stride_grouped((arg368_1, arg369_1), ((48, ), (1152, 48, 1, 1)), ((1, ), (48, 1, 1, 1)), 'input')
            buf231 = reinterpret_tensor(buf229, (1, 1152), (1152, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [y_77, scale_96, scale_97, mul_58, flatten_79, y_78], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76.run(buf230, arg368_1, arg369_1, buf231, 1152, 48, stream=raw_stream0)
            del arg368_1
            del arg369_1
            assert_size_stride(arg370_1, (1152, ), (1, ), 'input')
            buf232 = buf228; del buf228  # reuse
            # Topologically Sorted Source Nodes: [input_174, y_79, scale_98, scale_99, input_175], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77.run(buf232, buf231, arg370_1, 73728, stream=raw_stream0)
            del arg370_1
            assert_size_stride(arg371_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_174, y_79, scale_98, scale_99, input_175, input_176], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf233 = extern_kernels.convolution(buf232, arg371_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf233, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg371_1
            del buf232
            assert_size_stride_grouped((arg372_1, arg373_1, arg374_1, arg375_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf234 = buf233; del buf233  # reuse
            # Topologically Sorted Source Nodes: [input_177, result_13], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_78.run(buf234, arg372_1, arg373_1, arg374_1, arg375_1, buf223, 12288, stream=raw_stream0)
            del arg372_1
            del arg373_1
            del arg374_1
            del arg375_1
            del buf223
            assert_size_stride(arg376_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_178], Original ATen: [aten.convolution]
            buf235 = extern_kernels.convolution(buf234, arg376_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf235, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg376_1
            assert_size_stride_grouped((arg377_1, arg378_1, arg379_1, arg380_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf236 = buf235; del buf235  # reuse
            buf237 = buf236; del buf236  # reuse
            # Topologically Sorted Source Nodes: [input_179, input_180], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_73.run(buf237, arg377_1, arg378_1, arg379_1, arg380_1, 73728, stream=raw_stream0)
            del arg377_1
            del arg378_1
            del arg379_1
            del arg380_1
            assert_size_stride(arg381_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_180, input_181], Original ATen: [aten.silu, aten.convolution]
            buf238 = extern_kernels.convolution(buf237, arg381_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf238, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg381_1
            del buf237
            assert_size_stride_grouped((arg382_1, arg383_1, arg384_1, arg385_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf239 = buf238; del buf238  # reuse
            buf240 = reinterpret_tensor(buf231, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [input_182, input_183, scale_100], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74.run(buf239, arg382_1, arg383_1, arg384_1, arg385_1, buf240, 1152, 64, stream=raw_stream0)
            del arg382_1
            del arg383_1
            del arg384_1
            del arg385_1
            assert_size_stride(arg386_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            buf241 = buf230; del buf230  # reuse
            # Topologically Sorted Source Nodes: [input_183, scale_100, v_40, getitem_80, flatten_81, mul_60, y_80], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75.run(buf240, arg386_1, buf241, 48, 1152, stream=raw_stream0)
            del arg386_1
            assert_size_stride_grouped((arg387_1, arg388_1), ((48, ), (1152, 48, 1, 1)), ((1, ), (48, 1, 1, 1)), 'input')
            buf242 = reinterpret_tensor(buf240, (1, 1152), (1152, 1), 0); del buf240  # reuse
            # Topologically Sorted Source Nodes: [y_81, scale_101, scale_102, mul_61, flatten_83, y_82], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76.run(buf241, arg387_1, arg388_1, buf242, 1152, 48, stream=raw_stream0)
            del arg387_1
            del arg388_1
            assert_size_stride(arg389_1, (1152, ), (1, ), 'input')
            buf243 = buf239; del buf239  # reuse
            # Topologically Sorted Source Nodes: [input_183, y_83, scale_103, scale_104, input_184], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77.run(buf243, buf242, arg389_1, 73728, stream=raw_stream0)
            del arg389_1
            assert_size_stride(arg390_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_183, y_83, scale_103, scale_104, input_184, input_185], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf244 = extern_kernels.convolution(buf243, arg390_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf244, (1, 192, 8, 8), (12288, 1, 1536, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg390_1
            del buf243
            assert_size_stride_grouped((arg391_1, arg392_1, arg393_1, arg394_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf245 = buf244; del buf244  # reuse
            # Topologically Sorted Source Nodes: [input_186, result_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_78.run(buf245, arg391_1, arg392_1, arg393_1, arg394_1, buf234, 12288, stream=raw_stream0)
            del arg391_1
            del arg392_1
            del arg393_1
            del arg394_1
            del buf234
            assert_size_stride(arg395_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_186, result_14, input_187], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf246 = extern_kernels.convolution(buf245, arg395_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf246, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg395_1
            del buf245
            assert_size_stride_grouped((arg396_1, arg397_1, arg398_1, arg399_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf247 = buf246; del buf246  # reuse
            buf248 = buf247; del buf247  # reuse
            # Topologically Sorted Source Nodes: [input_188, input_189], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_73.run(buf248, arg396_1, arg397_1, arg398_1, arg399_1, 73728, stream=raw_stream0)
            del arg396_1
            del arg397_1
            del arg398_1
            del arg399_1
            assert_size_stride(arg400_1, (1152, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_189, input_190], Original ATen: [aten.silu, aten.convolution]
            buf249 = extern_kernels.convolution(buf248, arg400_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf249, (1, 1152, 8, 8), (73728, 1, 9216, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg400_1
            del buf248
            assert_size_stride_grouped((arg401_1, arg402_1, arg403_1, arg404_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf250 = buf249; del buf249  # reuse
            buf251 = reinterpret_tensor(buf242, (1, 1152, 1, 1), (1152, 1, 1152, 1152), 0); del buf242  # reuse
            # Topologically Sorted Source Nodes: [input_191, input_192, scale_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_74.run(buf250, arg401_1, arg402_1, arg403_1, arg404_1, buf251, 1152, 64, stream=raw_stream0)
            del arg401_1
            del arg402_1
            del arg403_1
            del arg404_1
            assert_size_stride(arg405_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            buf252 = buf241; del buf241  # reuse
            # Topologically Sorted Source Nodes: [input_192, scale_105, v_42, getitem_84, flatten_85, mul_63, y_84], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_75.run(buf251, arg405_1, buf252, 48, 1152, stream=raw_stream0)
            del arg405_1
            assert_size_stride_grouped((arg406_1, arg407_1), ((48, ), (1152, 48, 1, 1)), ((1, ), (48, 1, 1, 1)), 'input')
            buf253 = reinterpret_tensor(buf251, (1, 1152), (1152, 1), 0); del buf251  # reuse
            # Topologically Sorted Source Nodes: [y_85, scale_106, scale_107, mul_64, flatten_87, y_86], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_76.run(buf252, arg406_1, arg407_1, buf253, 1152, 48, stream=raw_stream0)
            del arg406_1
            del arg407_1
            del buf252
            assert_size_stride(arg408_1, (1152, ), (1, ), 'input')
            buf254 = buf250; del buf250  # reuse
            # Topologically Sorted Source Nodes: [input_192, y_87, scale_108, scale_109, input_193], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_77.run(buf254, buf253, arg408_1, 73728, stream=raw_stream0)
            del arg408_1
            del buf253
            assert_size_stride(arg409_1, (320, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_192, y_87, scale_108, scale_109, input_193, input_194], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf255 = extern_kernels.convolution(buf254, arg409_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf255, (1, 320, 8, 8), (20480, 1, 2560, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg409_1
            del buf254
            assert_size_stride_grouped((arg410_1, arg411_1, arg412_1, arg413_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf256 = buf255; del buf255  # reuse
            # Topologically Sorted Source Nodes: [input_195], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_79.run(buf256, arg410_1, arg411_1, arg412_1, arg413_1, 20480, stream=raw_stream0)
            del arg410_1
            del arg411_1
            del arg412_1
            del arg413_1
            assert_size_stride(arg414_1, (1920, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_196], Original ATen: [aten.convolution]
            buf257 = extern_kernels.convolution(buf256, arg414_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf257, (1, 1920, 8, 8), (122880, 1, 15360, 1920), torch.float32, 'torch.ops.aten.convolution.default')
            del arg414_1
            assert_size_stride_grouped((arg415_1, arg416_1, arg417_1, arg418_1), ((1920, ), (1920, ), (1920, ), (1920, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf258 = buf257; del buf257  # reuse
            buf259 = buf258; del buf258  # reuse
            # Topologically Sorted Source Nodes: [input_197, input_198], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_80.run(buf259, arg415_1, arg416_1, arg417_1, arg418_1, 122880, stream=raw_stream0)
            del arg415_1
            del arg416_1
            del arg417_1
            del arg418_1
            assert_size_stride(arg419_1, (1920, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_198, input_199], Original ATen: [aten.silu, aten.convolution]
            buf260 = extern_kernels.convolution(buf259, arg419_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1920, bias=None)
            assert_tensor_metadata(buf260, (1, 1920, 8, 8), (122880, 1, 15360, 1920), torch.float32, 'torch.ops.aten.convolution.default')
            del arg419_1
            del buf259
            assert_size_stride_grouped((arg420_1, arg421_1, arg422_1, arg423_1), ((1920, ), (1920, ), (1920, ), (1920, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf261 = buf260; del buf260  # reuse
            buf262 = reinterpret_tensor(buf88, (1, 1920, 1, 1), (1920, 1, 1920, 1920), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [input_200, input_201, scale_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_81.run(buf261, arg420_1, arg421_1, arg422_1, arg423_1, buf262, 1920, 64, stream=raw_stream0)
            del arg420_1
            del arg421_1
            del arg422_1
            del arg423_1
            assert_size_stride(arg424_1, (80, 1920, 1, 1), (1920, 1, 1, 1), 'input')
            buf263 = empty_strided_cuda((1, 80), (80, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_201, scale_110, v_44, getitem_88, flatten_89, mul_66, y_88], Original ATen: [aten.silu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_mul_silu_sum_unsqueeze_view_82.run(buf262, arg424_1, buf263, 80, 1920, stream=raw_stream0)
            del arg424_1
            assert_size_stride_grouped((arg425_1, arg426_1), ((80, ), (1920, 80, 1, 1)), ((1, ), (80, 1, 1, 1)), 'input')
            buf264 = reinterpret_tensor(buf262, (1, 1920), (1920, 1), 0); del buf262  # reuse
            # Topologically Sorted Source Nodes: [y_89, scale_111, scale_112, mul_67, flatten_91, y_90], Original ATen: [aten.add, aten.unsqueeze, aten.silu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_silu_squeeze_sum_unsqueeze_view_83.run(buf263, arg425_1, arg426_1, buf264, 1920, 80, stream=raw_stream0)
            del arg425_1
            del arg426_1
            del buf263
            assert_size_stride(arg427_1, (1920, ), (1, ), 'input')
            buf265 = buf261; del buf261  # reuse
            # Topologically Sorted Source Nodes: [input_201, y_91, scale_113, scale_114, input_202], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_mul_sigmoid_silu_unsqueeze_84.run(buf265, buf264, arg427_1, 122880, stream=raw_stream0)
            del arg427_1
            del buf264
            assert_size_stride(arg428_1, (320, 1920, 1, 1), (1920, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_201, y_91, scale_113, scale_114, input_202, input_203], Original ATen: [aten.silu, aten.add, aten.unsqueeze, aten.sigmoid, aten.mul, aten.convolution]
            buf266 = extern_kernels.convolution(buf265, arg428_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf266, (1, 320, 8, 8), (20480, 1, 2560, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg428_1
            del buf265
            assert_size_stride_grouped((arg429_1, arg430_1, arg431_1, arg432_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf267 = buf266; del buf266  # reuse
            # Topologically Sorted Source Nodes: [input_204, result_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_85.run(buf267, arg429_1, arg430_1, arg431_1, arg432_1, buf256, 20480, stream=raw_stream0)
            del arg429_1
            del arg430_1
            del arg431_1
            del arg432_1
            del buf256
            assert_size_stride(arg433_1, (1280, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_204, result_15, input_205], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf268 = extern_kernels.convolution(buf267, arg433_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf268, (1, 1280, 8, 8), (81920, 1, 10240, 1280), torch.float32, 'torch.ops.aten.convolution.default')
            del arg433_1
            del buf267
            assert_size_stride_grouped((arg434_1, arg435_1, arg436_1, arg437_1), ((1280, ), (1280, ), (1280, ), (1280, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf269 = buf268; del buf268  # reuse
            buf270 = empty_strided_cuda((1, 1280, 1, 1), (1280, 1, 1280, 1280), torch.float32)
            buf271 = buf270; del buf270  # reuse
            # Topologically Sorted Source Nodes: [input_206, input_207, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_86.run(buf269, buf271, arg434_1, arg435_1, arg436_1, arg437_1, 1280, 64, stream=raw_stream0)
            del arg434_1
            del arg435_1
            del arg436_1
            del arg437_1
            del buf269
            assert_size_stride_grouped((arg439_1, arg438_1), ((1000, ), (1000, 1280)), ((1, ), (1280, 1)), 'input')
            buf272 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_207, x, x_1, input_209], Original ATen: [aten.silu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg439_1, reinterpret_tensor(buf271, (1, 1280), (0, 1), 0), reinterpret_tensor(arg438_1, (1280, 1000), (1, 1280), 0), alpha=1, beta=1, out=buf272)
            del arg438_1
            del arg439_1
            del buf271
        return (buf272, )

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

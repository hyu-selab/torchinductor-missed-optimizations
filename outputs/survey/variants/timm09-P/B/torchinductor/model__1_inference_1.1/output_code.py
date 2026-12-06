# AOT ID: ['1_inference']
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
#   %arg1_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/f5/cf5ucelnlxqseimfwwpvrow2on2hnj4hk2teqljfbkp5qorvhv5k.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[8, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1728, 'x': 864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 24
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


# kernel path: /workspace/work/survey/cache/wc/cwc7625kmkda6ncbxnjjer4u2ic37v5rkdsom4rvi5ht7x2riify.py
# Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   x_1 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   x_2 => relu
# Graph fragment:
#   %convolution : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %unsqueeze : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %relu : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_1,), kwargs = {})
#   return %relu
triton_poi_fused__native_batch_norm_legit_no_training_relu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1204352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 8)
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


# kernel path: /workspace/work/survey/cache/oi/coir5wudiga24n3psgi6qb7yxm5ioayez4uv63bdrd2wfjb3ujrf.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_2 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   input_3 => relu_1
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 4, 112, 112][50176, 1, 448, 4]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %unsqueeze_8 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_2 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_3 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   %relu_1 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_3,), kwargs = {})
#   return %relu_1
triton_poi_fused__native_batch_norm_legit_no_training_relu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 602176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 4)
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


# kernel path: /workspace/work/survey/cache/4m/c4mu7hhelfx7664k3qgzsg6muqhxglicrbjozvzqb5mfuzhprg2t.py
# Topologically Sorted Source Nodes: [input_5, batch_norm_3, x2, x_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_3 => add_6, add_7, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_5 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   x2 => add_8
#   x_3 => relu_2
# Graph fragment:
#   %convolution_2 : Tensor "f32[1, 4, 112, 112][50176, 1, 448, 4]cuda:0" = PlaceHolder[target=convolution_2]
#   %arg12_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %arg13_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg14_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %arg15_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg15_1]
#   %relu_1 : Tensor "f32[1, 4, 112, 112][50176, 1, 448, 4]cuda:0" = PlaceHolder[target=relu_1]
#   %arg16_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %add_8 : Tensor "f32[1, 4, 112, 112][50176, 1, 448, 4]cuda:0" = PlaceHolder[target=add_8]
#   %unsqueeze_16 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_4 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_23), kwargs = {})
#   %unsqueeze_24 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg16_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_1, %unsqueeze_25), kwargs = {})
#   %add_6 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg17_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[4][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[4, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_7 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   %add_8 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %add_7), kwargs = {})
#   %relu_2 : Tensor "f32[1, 4, 112, 112][50176, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_8,), kwargs = {})
#   return %add_8,%relu_2
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 802944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 4)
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


# kernel path: /workspace/work/survey/cache/a4/ca4cjm4qkndzbrfn3lcr4w74d3xtoc4p4kvacxa45mufccna5zcy.py
# Topologically Sorted Source Nodes: [input_7], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_7 => add_10, add_9, mul_8, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg21_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %arg22_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %unsqueeze_32 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg21_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_33), kwargs = {})
#   %add_9 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg22_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_9,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg23_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_10 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %unsqueeze_39), kwargs = {})
#   return %add_10
triton_poi_fused__native_batch_norm_legit_no_training_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1204352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 8)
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


# kernel path: /workspace/work/survey/cache/6m/c6m4a7mghyh2wrhyudxxf6yh5xsknluveli4gdlr36ixohmuc4kd.py
# Topologically Sorted Source Nodes: [input_9, batch_norm_6, x2_1, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_6 => add_13, add_14, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_9 => add_11, add_12, mul_10, mul_11, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   x2_1 => add_15
#   x_4 => add_16
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg26_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %add_10 : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=add_10]
#   %arg30_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %arg31_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %arg32_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_15 : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=add_15]
#   %relu : Tensor "f32[1, 8, 112, 112][100352, 1, 896, 8]cuda:0" = PlaceHolder[target=relu]
#   %unsqueeze_40 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg26_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_41), kwargs = {})
#   %add_11 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg28_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_12 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_47), kwargs = {})
#   %unsqueeze_48 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %unsqueeze_49), kwargs = {})
#   %add_13 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg33_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   %add_15 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %add_14), kwargs = {})
#   %add_16 : Tensor "f32[1, 8, 112, 112][100352, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %relu), kwargs = {})
#   return %add_15,%add_16
triton_poi_fused__native_batch_norm_legit_no_training_add_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2007296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 8)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wf/cwf5npbagcfk5r6e3hgcg6mih5iognhvfxys2shyw5mc2bc2oaks.py
# Topologically Sorted Source Nodes: [input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_11 => add_17, add_18, mul_14, mul_15, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   input_12 => relu_3
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 12, 112, 112][150528, 1, 1344, 12]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg35_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %arg36_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %unsqueeze_56 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_57), kwargs = {})
#   %add_17 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg36_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_63), kwargs = {})
#   %relu_3 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_18,), kwargs = {})
#   return %relu_3
triton_poi_fused__native_batch_norm_legit_no_training_relu_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1806528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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


# kernel path: /workspace/work/survey/cache/ws/cwse5x7vn5pguoggk2yhkvvxspj6aaeulfjosbqxck2adwtxswfk.py
# Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_20 => add_33, add_34, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
# Graph fragment:
#   %convolution_10 : Tensor "f32[1, 8, 56, 56][25088, 1, 448, 8]cuda:0" = PlaceHolder[target=convolution_10]
#   %arg68_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %arg69_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %unsqueeze_112 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg68_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 8, 56, 56][25088, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_113), kwargs = {})
#   %add_33 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg69_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[8][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 8, 56, 56][25088, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg70_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_29 : Tensor "f32[1, 8, 56, 56][25088, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[8, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[8, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_34 : Tensor "f32[1, 8, 56, 56][25088, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_119), kwargs = {})
#   return %add_34
triton_poi_fused__native_batch_norm_legit_no_training_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 301184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25088
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 8)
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


# kernel path: /workspace/work/survey/cache/y2/cy2jmizbfryi24auyyuslv2gstrtzaccwpxdchfu66se5mlgpr6e.py
# Topologically Sorted Source Nodes: [input_14, batch_norm_9, x2_2, x_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_9 => add_21, add_22, mul_18, mul_19, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   input_14 => add_19, add_20, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   x2_2 => add_23
#   x_5 => relu_4
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 12, 112, 112][150528, 1, 1344, 12]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg40_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %arg41_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %relu_3 : Tensor "f32[1, 12, 112, 112][150528, 1, 1344, 12]cuda:0" = PlaceHolder[target=relu_3]
#   %arg44_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %arg45_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %arg47_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %add_23 : Tensor "f32[1, 12, 112, 112][150528, 1, 1344, 12]cuda:0" = PlaceHolder[target=add_23]
#   %unsqueeze_64 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_65), kwargs = {})
#   %add_19 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg41_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_20 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %unsqueeze_72 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_3, %unsqueeze_73), kwargs = {})
#   %add_21 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg45_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg46_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg47_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_22 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %unsqueeze_79), kwargs = {})
#   %add_23 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %add_22), kwargs = {})
#   %relu_4 : Tensor "f32[1, 12, 112, 112][150528, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_23,), kwargs = {})
#   return %add_23,%relu_4
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2408832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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


# kernel path: /workspace/work/survey/cache/ca/ccama2fyrouux2xgquhpdlgpulxe7vvhmjfvtxyslj3o2esmugjg.py
# Topologically Sorted Source Nodes: [x_7], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_7 => add_24, add_25, mul_20, mul_21, rsqrt_10, sub_10, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg49_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %unsqueeze_80 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %sub_10 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_81), kwargs = {})
#   %add_24 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg50_1, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_24,), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_10, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %unsqueeze_83), kwargs = {})
#   %unsqueeze_84 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg51_1, -1), kwargs = {})
#   %unsqueeze_85 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_84, -1), kwargs = {})
#   %mul_21 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %unsqueeze_85), kwargs = {})
#   %unsqueeze_86 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_87 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_86, -1), kwargs = {})
#   %add_25 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %unsqueeze_87), kwargs = {})
#   return %add_25
triton_poi_fused__native_batch_norm_legit_no_training_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 451776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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


# kernel path: /workspace/work/survey/cache/v4/cv4qisjnr2jbfmyxbazquzt3zj6w5mtvkfdufp3epb5qrghjs7yh.py
# Topologically Sorted Source Nodes: [input_18, batch_norm_13, x2_3, input_22, x_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_13 => add_30, add_31, mul_26, mul_27, rsqrt_13, sub_13, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
#   input_18 => add_28, add_29, mul_24, mul_25, rsqrt_12, sub_12, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99
#   input_22 => add_35, add_36, mul_30, mul_31, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
#   x2_3 => add_32
#   x_8 => add_37
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg59_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %arg61_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg61_1]
#   %arg62_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %add_27 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=add_27]
#   %arg63_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %arg64_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %arg66_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %add_32 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=add_32]
#   %convolution_11 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg73_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %arg74_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %arg75_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %arg76_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg76_1]
#   %unsqueeze_96 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_97), kwargs = {})
#   %add_28 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg60_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg61_1, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %add_29 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_103), kwargs = {})
#   %unsqueeze_104 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg63_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %sub_13 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_27, %unsqueeze_105), kwargs = {})
#   %add_30 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg64_1, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_13, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg65_1, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_27 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_31 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %unsqueeze_111), kwargs = {})
#   %add_32 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_29, %add_31), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_121), kwargs = {})
#   %add_35 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg74_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_35,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_30 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg75_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_31 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg76_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_36 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %unsqueeze_127), kwargs = {})
#   %add_37 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_32, %add_36), kwargs = {})
#   return %add_32,%add_37
triton_poi_fused__native_batch_norm_legit_no_training_add_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 753216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp26 = tmp24 - tmp25
    tmp28 = tmp27 + tmp4
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp26 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tmp23 + tmp34
    tl.store(in_out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dh/cdhpqitksks2otevkaaqbibfhg656nmwddplyj3ogmsdqptbj6hl.py
# Topologically Sorted Source Nodes: [input_24, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_24 => add_38, add_39, mul_32, mul_33, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_25 => relu_5
# Graph fragment:
#   %convolution_12 : Tensor "f32[1, 20, 56, 56][62720, 1, 1120, 20]cuda:0" = PlaceHolder[target=convolution_12]
#   %arg78_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %arg80_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %arg81_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg81_1]
#   %unsqueeze_128 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg78_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_129), kwargs = {})
#   %add_38 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg79_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_38,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg80_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_33 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg81_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_39 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_135), kwargs = {})
#   %relu_5 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_39,), kwargs = {})
#   return %relu_5
triton_poi_fused__native_batch_norm_legit_no_training_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 752960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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


# kernel path: /workspace/work/survey/cache/dz/cdzsw5jjtuglyeoppfpuw5gfufrceibyiq2gee4v4vxsdty3amxi.py
# Topologically Sorted Source Nodes: [input_27, batch_norm_18, x2_4, x_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_18 => add_42, add_43, mul_36, mul_37, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   input_27 => add_40, add_41, mul_34, mul_35, rsqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   x2_4 => add_44
#   x_9 => relu_6
# Graph fragment:
#   %convolution_13 : Tensor "f32[1, 20, 56, 56][62720, 1, 1120, 20]cuda:0" = PlaceHolder[target=convolution_13]
#   %arg83_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg83_1]
#   %arg84_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg84_1]
#   %arg85_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg85_1]
#   %arg86_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg86_1]
#   %relu_5 : Tensor "f32[1, 20, 56, 56][62720, 1, 1120, 20]cuda:0" = PlaceHolder[target=relu_5]
#   %arg87_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg87_1]
#   %arg88_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %arg89_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %arg90_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %add_44 : Tensor "f32[1, 20, 56, 56][62720, 1, 1120, 20]cuda:0" = PlaceHolder[target=add_44]
#   %unsqueeze_136 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg83_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_137), kwargs = {})
#   %add_40 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg84_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_35 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_34, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg86_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_41 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_143), kwargs = {})
#   %unsqueeze_144 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg87_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_5, %unsqueeze_145), kwargs = {})
#   %add_42 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg88_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg89_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_43 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %unsqueeze_151), kwargs = {})
#   %add_44 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %add_43), kwargs = {})
#   %relu_6 : Tensor "f32[1, 20, 56, 56][62720, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_44,), kwargs = {})
#   return %add_44,%relu_6
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1004160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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


# kernel path: /workspace/work/survey/cache/z2/cz2dpnkjzioy5jzkjgxxhvt4nhvffykzb54oqh2or3dwyvhp72io.py
# Topologically Sorted Source Nodes: [input_31, batch_norm_21, x2_5, x_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_21 => add_49, add_50, mul_42, mul_43, rsqrt_21, sub_21, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175
#   input_31 => add_47, add_48, mul_40, mul_41, rsqrt_20, sub_20, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   x2_5 => add_51
#   x_10 => add_52
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg97_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %add_46 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=add_46]
#   %arg101_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg101_1]
#   %arg102_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %arg103_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %add_51 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=add_51]
#   %add_37 : Tensor "f32[1, 12, 56, 56][37632, 1, 672, 12]cuda:0" = PlaceHolder[target=add_37]
#   %unsqueeze_160 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %sub_20 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_161), kwargs = {})
#   %add_47 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_47,), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_20, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_40 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg99_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %unsqueeze_165), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %add_48 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_167), kwargs = {})
#   %unsqueeze_168 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_46, %unsqueeze_169), kwargs = {})
#   %add_49 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg102_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_49,), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg103_1, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %mul_43 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_173), kwargs = {})
#   %unsqueeze_174 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg104_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %add_50 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %unsqueeze_175), kwargs = {})
#   %add_51 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %add_50), kwargs = {})
#   %add_52 : Tensor "f32[1, 12, 56, 56][37632, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_51, %add_37), kwargs = {})
#   return %add_51,%add_52
triton_poi_fused__native_batch_norm_legit_no_training_add_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 753024}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5m/c5m74pzanbglzwgpwjyelhbreemqg7nzirdkeya4uj4mbv6repck.py
# Topologically Sorted Source Nodes: [input_42], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_42 => add_72, add_73, mul_61, mul_62, rsqrt_29, sub_29, unsqueeze_246, unsqueeze_247, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253
# Graph fragment:
#   %convolution_21 : Tensor "f32[1, 12, 28, 28][9408, 1, 336, 12]cuda:0" = PlaceHolder[target=convolution_21]
#   %arg143_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg143_1]
#   %arg144_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg144_1]
#   %arg145_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg145_1]
#   %arg146_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg146_1]
#   %unsqueeze_246 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg143_1, -1), kwargs = {})
#   %unsqueeze_247 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_246, -1), kwargs = {})
#   %sub_29 : Tensor "f32[1, 12, 28, 28][9408, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %unsqueeze_247), kwargs = {})
#   %add_72 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg144_1, 1e-05), kwargs = {})
#   %rsqrt_29 : Tensor "f32[12][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_72,), kwargs = {})
#   %unsqueeze_248 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_29, -1), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, -1), kwargs = {})
#   %mul_61 : Tensor "f32[1, 12, 28, 28][9408, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %unsqueeze_249), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg145_1, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 12, 28, 28][9408, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %unsqueeze_251), kwargs = {})
#   %unsqueeze_252 : Tensor "f32[12, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg146_1, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[12, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %add_73 : Tensor "f32[1, 12, 28, 28][9408, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %unsqueeze_253), kwargs = {})
#   return %add_73
triton_poi_fused__native_batch_norm_legit_no_training_15 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 113088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 9408
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 12)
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


# kernel path: /workspace/work/survey/cache/nr/cnrw4isug3xrdgl2azoys3zwqrpgeyuplq5uabhfzp76qy7ibxgw.py
# Topologically Sorted Source Nodes: [x_13], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_13 => add_60, add_61, mul_50, mul_51, rsqrt_25, sub_25, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
# Graph fragment:
#   %convolution_18 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=convolution_18]
#   %arg120_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg120_1]
#   %arg121_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %arg123_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %unsqueeze_200 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg120_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_201), kwargs = {})
#   %add_60 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg121_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_60,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg122_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg123_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_61 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_207), kwargs = {})
#   return %add_61
triton_poi_fused__native_batch_norm_legit_no_training_16 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 188480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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


# kernel path: /workspace/work/survey/cache/ff/cffhjwqxnlwuyw4xkdqlyscq5477ib6se6zhzvw3nqetk5dntkh5.py
# Topologically Sorted Source Nodes: [x_se], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   x_se => mean
# Graph fragment:
#   %add_61 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_61]
#   %mean : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_61, [2, 3], True), kwargs = {})
#   return %buf46
triton_red_fused_mean_17 = async_compile.triton('triton_red_fused_mean_17', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 63840, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_17(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 140
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 20)
    x1 = xindex // 20
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 20*r0_2 + 2240*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/up/cupzosxj2gwleddamipo4i43ayfjdpwllsgsahjuimqz5vtofwtf.py
# Topologically Sorted Source Nodes: [x_se], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   x_se => mean
# Graph fragment:
#   %buf46 : Tensor "f32[1, 20, 1, 1, 7][140, 1, 140, 140, 20]cuda:0" = PlaceHolder[target=buf46]
#   %mean : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_61, [2, 3], True), kwargs = {})
#   return %buf47
triton_per_fused_mean_18 = async_compile.triton('triton_per_fused_mean_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_18(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 20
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
    tmp0 = tl.load(in_ptr0 + (x0 + 20*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ng/cngnafy65byga3u5qumd7fge7z6tvlvsqnxv5qobydlrl6wngttq.py
# Topologically Sorted Source Nodes: [x_se, v, getitem, flatten_1, mul, y], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_1 => view_1
#   getitem => unsqueeze_208
#   mul => mul_52
#   v => view
#   x_se => mean
#   y => sum_1
# Graph fragment:
#   %buf47 : Tensor "f32[1, 20, 1, 1][20, 1, 20, 20]cuda:0" = PlaceHolder[target=buf47]
#   %arg124_1 : Tensor "f32[8, 20, 1, 1][20, 1, 1, 1]cuda:0" = PlaceHolder[target=arg124_1]
#   %mean : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_61, [2, 3], True), kwargs = {})
#   %view : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean, [1, 20]), kwargs = {})
#   %unsqueeze_208 : Tensor "f32[1, 1, 20][20, 20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view, 1), kwargs = {})
#   %view_1 : Tensor "f32[8, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg124_1, [8, 20]), kwargs = {})
#   %mul_52 : Tensor "f32[1, 8, 20][160, 20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_208, %view_1), kwargs = {})
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_52, [-1]), kwargs = {})
#   return %sum_1
triton_per_fused_mean_mul_sum_unsqueeze_view_19 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_19', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 64, 'r0_': 720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_19(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8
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
    tmp3 = tl.load(in_ptr1 + (r0_1 + 20*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 784.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rf/crfhnoloikhpp3p63j5aitxsfueevl7x6j6aip3ggy7a5dze274o.py
# Topologically Sorted Source Nodes: [y_1, x_se_1, x_se_2, mul_1, flatten_3, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_3 => view_4
#   mul_1 => mul_53, unsqueeze_217, unsqueeze_218, unsqueeze_219, view_5
#   x_se_1 => unsqueeze_209, unsqueeze_210
#   x_se_2 => relu_9, squeeze, squeeze_1
#   y_1 => add_62
#   y_2 => sum_2
# Graph fragment:
#   %sum_1 : Tensor "f32[1, 8][8, 1]cuda:0" = PlaceHolder[target=sum_1]
#   %arg125_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %arg126_1 : Tensor "f32[20, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=arg126_1]
#   %add_62 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_1, %arg125_1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_62, 2), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_209, 3), kwargs = {})
#   %relu_9 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_210,), kwargs = {})
#   %squeeze : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%relu_9, 3), kwargs = {})
#   %squeeze_1 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze, 2), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_1, 2), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_217, 3), kwargs = {})
#   %view_5 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_218, [1, 8]), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[1, 1, 8][8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_5, 1), kwargs = {})
#   %view_4 : Tensor "f32[20, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg126_1, [20, 8]), kwargs = {})
#   %mul_53 : Tensor "f32[1, 20, 8][160, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_219, %view_4), kwargs = {})
#   %sum_2 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_53, [-1]), kwargs = {})
#   return %sum_2
triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_20 = async_compile.triton('triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_20', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 160, 'r0_': 704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_20(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 20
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


# kernel path: /workspace/work/survey/cache/el/celo6gozqoprtxrhkonqdt76zyyfsbfaarndk6i6qcu7nq43ycyd.py
# Topologically Sorted Source Nodes: [y_3, x_se_3, hardsigmoid, x_14], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid => add_64, clamp_max, clamp_min, div
#   x_14 => mul_54
#   x_se_3 => unsqueeze_220, unsqueeze_221
#   y_3 => add_63
# Graph fragment:
#   %add_61 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_61]
#   %sum_2 : Tensor "f32[1, 20][20, 1]cuda:0" = PlaceHolder[target=sum_2]
#   %arg127_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %add_63 : Tensor "f32[1, 20][20, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_2, %arg127_1), kwargs = {})
#   %unsqueeze_220 : Tensor "f32[1, 20, 1][20, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_63, 2), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_220, 3), kwargs = {})
#   %add_64 : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_221, 3), kwargs = {})
#   %clamp_min : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_64, 0), kwargs = {})
#   %clamp_max : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min, 6), kwargs = {})
#   %div : Tensor "f32[1, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max, 6), kwargs = {})
#   %mul_54 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_61, %div), kwargs = {})
#   return %mul_54
triton_poi_fused_add_hardsigmoid_mul_unsqueeze_21 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_unsqueeze_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_unsqueeze_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 188320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_unsqueeze_21(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tl.full([1], 3.0, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0, tl.float32)
    tmp7 = tl.maximum(tmp5, tmp6, tl.PropagateNan.ALL)
    tmp8 = tl.full([1], 6.0, tl.float32)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp0 * tmp11
    tl.store(in_out_ptr0 + (x2), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zm/czmoue6vyujkhfveru4rml55wr4hd3n5ldquh6yqpkkp5fleq3gs.py
# Topologically Sorted Source Nodes: [input_40, batch_norm_28, x2_7, input_44, x_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_28 => add_69, add_70, mul_59, mul_60, rsqrt_28, sub_28, unsqueeze_238, unsqueeze_239, unsqueeze_240, unsqueeze_241, unsqueeze_242, unsqueeze_243, unsqueeze_244, unsqueeze_245
#   input_40 => add_67, add_68, mul_57, mul_58, rsqrt_27, sub_27, unsqueeze_230, unsqueeze_231, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, unsqueeze_236, unsqueeze_237
#   input_44 => add_74, add_75, mul_63, mul_64, rsqrt_30, sub_30, unsqueeze_254, unsqueeze_255, unsqueeze_256, unsqueeze_257, unsqueeze_258, unsqueeze_259, unsqueeze_260, unsqueeze_261
#   x2_7 => add_71
#   x_15 => add_76
# Graph fragment:
#   %convolution_20 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=convolution_20]
#   %arg134_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg134_1]
#   %arg135_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg135_1]
#   %arg136_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg136_1]
#   %arg137_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg137_1]
#   %add_66 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_66]
#   %arg138_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg138_1]
#   %arg139_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg139_1]
#   %arg140_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg140_1]
#   %arg141_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %add_71 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_71]
#   %convolution_22 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=convolution_22]
#   %arg148_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg148_1]
#   %arg149_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %arg150_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %arg151_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %unsqueeze_230 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg134_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %sub_27 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_20, %unsqueeze_231), kwargs = {})
#   %add_67 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg135_1, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_67,), kwargs = {})
#   %unsqueeze_232 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_27, -1), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_232, -1), kwargs = {})
#   %mul_57 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %unsqueeze_233), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg136_1, -1), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, -1), kwargs = {})
#   %mul_58 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_57, %unsqueeze_235), kwargs = {})
#   %unsqueeze_236 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg137_1, -1), kwargs = {})
#   %unsqueeze_237 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_236, -1), kwargs = {})
#   %add_68 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_58, %unsqueeze_237), kwargs = {})
#   %unsqueeze_238 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg138_1, -1), kwargs = {})
#   %unsqueeze_239 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_238, -1), kwargs = {})
#   %sub_28 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_66, %unsqueeze_239), kwargs = {})
#   %add_69 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg139_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_69,), kwargs = {})
#   %unsqueeze_240 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_241 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_240, -1), kwargs = {})
#   %mul_59 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_241), kwargs = {})
#   %unsqueeze_242 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg140_1, -1), kwargs = {})
#   %unsqueeze_243 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_242, -1), kwargs = {})
#   %mul_60 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_59, %unsqueeze_243), kwargs = {})
#   %unsqueeze_244 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg141_1, -1), kwargs = {})
#   %unsqueeze_245 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_244, -1), kwargs = {})
#   %add_70 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_60, %unsqueeze_245), kwargs = {})
#   %add_71 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_68, %add_70), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg148_1, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %sub_30 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_255), kwargs = {})
#   %add_74 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg149_1, 1e-05), kwargs = {})
#   %rsqrt_30 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_74,), kwargs = {})
#   %unsqueeze_256 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_30, -1), kwargs = {})
#   %unsqueeze_257 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_256, -1), kwargs = {})
#   %mul_63 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_30, %unsqueeze_257), kwargs = {})
#   %unsqueeze_258 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg150_1, -1), kwargs = {})
#   %unsqueeze_259 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_258, -1), kwargs = {})
#   %mul_64 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_63, %unsqueeze_259), kwargs = {})
#   %unsqueeze_260 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg151_1, -1), kwargs = {})
#   %unsqueeze_261 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_260, -1), kwargs = {})
#   %add_75 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %unsqueeze_261), kwargs = {})
#   %add_76 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_71, %add_75), kwargs = {})
#   return %add_71,%add_76
triton_poi_fused__native_batch_norm_legit_no_training_add_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 314560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp26 = tmp24 - tmp25
    tmp28 = tmp27 + tmp4
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp26 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tmp23 + tmp34
    tl.store(in_out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/om/com7tzjg2ob4xacmzezcoypikn6ndc4ys3jxi4nn43iq4zd2fg2g.py
# Topologically Sorted Source Nodes: [input_46, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_46 => add_77, add_78, mul_65, mul_66, rsqrt_31, sub_31, unsqueeze_262, unsqueeze_263, unsqueeze_264, unsqueeze_265, unsqueeze_266, unsqueeze_267, unsqueeze_268, unsqueeze_269
#   input_47 => relu_10
# Graph fragment:
#   %convolution_23 : Tensor "f32[1, 32, 28, 28][25088, 1, 896, 32]cuda:0" = PlaceHolder[target=convolution_23]
#   %arg153_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg153_1]
#   %arg154_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg154_1]
#   %arg155_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %arg156_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %unsqueeze_262 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg153_1, -1), kwargs = {})
#   %unsqueeze_263 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_262, -1), kwargs = {})
#   %sub_31 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_23, %unsqueeze_263), kwargs = {})
#   %add_77 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg154_1, 1e-05), kwargs = {})
#   %rsqrt_31 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_77,), kwargs = {})
#   %unsqueeze_264 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_31, -1), kwargs = {})
#   %unsqueeze_265 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_264, -1), kwargs = {})
#   %mul_65 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %unsqueeze_265), kwargs = {})
#   %unsqueeze_266 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg155_1, -1), kwargs = {})
#   %unsqueeze_267 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_266, -1), kwargs = {})
#   %mul_66 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_65, %unsqueeze_267), kwargs = {})
#   %unsqueeze_268 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg156_1, -1), kwargs = {})
#   %unsqueeze_269 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_268, -1), kwargs = {})
#   %add_78 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_66, %unsqueeze_269), kwargs = {})
#   %relu_10 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_78,), kwargs = {})
#   return %relu_10
triton_poi_fused__native_batch_norm_legit_no_training_relu_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 301568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25088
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
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m4/cm4k5jwxmqnn3esvvlagkffcotq4kftm4f76f5ewntbxpapbjxgi.py
# Topologically Sorted Source Nodes: [input_49, batch_norm_33, x2_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_33 => add_81, add_82, mul_69, mul_70, rsqrt_33, sub_33, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285
#   input_49 => add_79, add_80, mul_67, mul_68, rsqrt_32, sub_32, unsqueeze_270, unsqueeze_271, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275, unsqueeze_276, unsqueeze_277
#   x2_8 => add_83
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 32, 28, 28][25088, 1, 896, 32]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg158_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg158_1]
#   %arg159_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg159_1]
#   %arg160_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg160_1]
#   %arg161_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %relu_10 : Tensor "f32[1, 32, 28, 28][25088, 1, 896, 32]cuda:0" = PlaceHolder[target=relu_10]
#   %arg162_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg162_1]
#   %arg163_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg163_1]
#   %arg164_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg164_1]
#   %arg165_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg165_1]
#   %unsqueeze_270 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg158_1, -1), kwargs = {})
#   %unsqueeze_271 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_270, -1), kwargs = {})
#   %sub_32 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_271), kwargs = {})
#   %add_79 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg159_1, 1e-05), kwargs = {})
#   %rsqrt_32 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_79,), kwargs = {})
#   %unsqueeze_272 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_32, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %mul_67 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_32, %unsqueeze_273), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg160_1, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %mul_68 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_67, %unsqueeze_275), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg161_1, -1), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, -1), kwargs = {})
#   %add_80 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_68, %unsqueeze_277), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg162_1, -1), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, -1), kwargs = {})
#   %sub_33 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_10, %unsqueeze_279), kwargs = {})
#   %add_81 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg163_1, 1e-05), kwargs = {})
#   %rsqrt_33 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_81,), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_33, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %mul_69 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_33, %unsqueeze_281), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg164_1, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_69, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg165_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %add_82 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_70, %unsqueeze_285), kwargs = {})
#   %add_83 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_80, %add_82), kwargs = {})
#   return %add_83
triton_poi_fused__native_batch_norm_legit_no_training_add_24 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 402432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25088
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
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2e/c2e4uxntljoqgf5l2wvka5otmayz2mqnkpmokpqjnvvjne7gnynx.py
# Topologically Sorted Source Nodes: [x_16, x_se_4], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_16 => relu_11
#   x_se_4 => mean_1
# Graph fragment:
#   %add_83 : Tensor "f32[1, 32, 28, 28][25088, 1, 896, 32]cuda:0" = PlaceHolder[target=add_83]
#   %relu_11 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   %mean_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_11, [2, 3], True), kwargs = {})
#   return %buf63
triton_red_fused_mean_relu_25 = async_compile.triton('triton_red_fused_mean_relu_25', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_relu_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 102144, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_relu_25(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 224
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 32)
    x1 = xindex // 32
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 32*r0_2 + 3584*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 0, tl.int32)
        tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uu/cuusveicj4cwfnjqtjruacs63rtjhhyvizc2t4ci2jq4wk5zh3an.py
# Topologically Sorted Source Nodes: [x_16, x_se_4], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_16 => relu_11
#   x_se_4 => mean_1
# Graph fragment:
#   %buf63 : Tensor "f32[1, 32, 1, 1, 7][224, 1, 224, 224, 32]cuda:0" = PlaceHolder[target=buf63]
#   %relu_11 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   %mean_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_11, [2, 3], True), kwargs = {})
#   return %buf64
triton_per_fused_mean_relu_26 = async_compile.triton('triton_per_fused_mean_relu_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 32, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_relu_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1152, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_relu_26(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    tmp0 = tl.load(in_ptr0 + (x0 + 32*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2l/c2llmvdzqfvcly2ykalwzukurtpvjer2lhcfxeuokn5ogwjrvj4t.py
# Topologically Sorted Source Nodes: [x_16, x_se_4, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_5 => view_7
#   getitem_4 => unsqueeze_286
#   mul_3 => mul_71
#   v_2 => view_6
#   x_16 => relu_11
#   x_se_4 => mean_1
#   y_4 => sum_3
# Graph fragment:
#   %buf64 : Tensor "f32[1, 32, 1, 1][32, 1, 32, 32]cuda:0" = PlaceHolder[target=buf64]
#   %arg166_1 : Tensor "f32[8, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=arg166_1]
#   %relu_11 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   %mean_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_11, [2, 3], True), kwargs = {})
#   %view_6 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_1, [1, 32]), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[1, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_6, 1), kwargs = {})
#   %view_7 : Tensor "f32[8, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg166_1, [8, 32]), kwargs = {})
#   %mul_71 : Tensor "f32[1, 8, 32][256, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_286, %view_7), kwargs = {})
#   %sum_3 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_71, [-1]), kwargs = {})
#   return %sum_3
triton_per_fused_mean_mul_relu_sum_unsqueeze_view_27 = async_compile.triton('triton_per_fused_mean_mul_relu_sum_unsqueeze_view_27', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_relu_sum_unsqueeze_view_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 64, 'r0_': 1152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_relu_sum_unsqueeze_view_27(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp1 = tl.full([1, 1], 784.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kk/ckk4m333tycjcog33uvmlqsv5adjeh6gtayxldsxy5b6glju2g7a.py
# Topologically Sorted Source Nodes: [y_5, x_se_5, x_se_6, mul_4, flatten_7, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_7 => view_10
#   mul_4 => mul_72, unsqueeze_295, unsqueeze_296, unsqueeze_297, view_11
#   x_se_5 => unsqueeze_287, unsqueeze_288
#   x_se_6 => relu_12, squeeze_2, squeeze_3
#   y_5 => add_84
#   y_6 => sum_4
# Graph fragment:
#   %sum_3 : Tensor "f32[1, 8][8, 1]cuda:0" = PlaceHolder[target=sum_3]
#   %arg167_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg167_1]
#   %arg168_1 : Tensor "f32[32, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=arg168_1]
#   %add_84 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_3, %arg167_1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_84, 2), kwargs = {})
#   %unsqueeze_288 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_287, 3), kwargs = {})
#   %relu_12 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_288,), kwargs = {})
#   %squeeze_2 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%relu_12, 3), kwargs = {})
#   %squeeze_3 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_2, 2), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[1, 8, 1][8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_3, 2), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_295, 3), kwargs = {})
#   %view_11 : Tensor "f32[1, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_296, [1, 8]), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[1, 1, 8][8, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_11, 1), kwargs = {})
#   %view_10 : Tensor "f32[32, 8][8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg168_1, [32, 8]), kwargs = {})
#   %mul_72 : Tensor "f32[1, 32, 8][256, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_297, %view_10), kwargs = {})
#   %sum_4 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_72, [-1]), kwargs = {})
#   return %sum_4
triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_28 = async_compile.triton('triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_28', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 1088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_28(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ys/cysu7yheqhxgky7pr4oczygrefkzo4jq4u6lmfj4o4laj3p6u5u7.py
# Topologically Sorted Source Nodes: [x_16, y_7, x_se_7, hardsigmoid_1, x_17], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid_1 => add_86, clamp_max_1, clamp_min_1, div_1
#   x_16 => relu_11
#   x_17 => mul_73
#   x_se_7 => unsqueeze_298, unsqueeze_299
#   y_7 => add_85
# Graph fragment:
#   %add_83 : Tensor "f32[1, 32, 28, 28][25088, 1, 896, 32]cuda:0" = PlaceHolder[target=add_83]
#   %sum_4 : Tensor "f32[1, 32][32, 1]cuda:0" = PlaceHolder[target=sum_4]
#   %arg169_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %relu_11 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   %add_85 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_4, %arg169_1), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_85, 2), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, 3), kwargs = {})
#   %add_86 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_299, 3), kwargs = {})
#   %clamp_min_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_86, 0), kwargs = {})
#   %clamp_max_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_1, 6), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_1, 6), kwargs = {})
#   %mul_73 : Tensor "f32[1, 32, 28, 28][25088, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_11, %div_1), kwargs = {})
#   return %mul_73
triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_29 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 301312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_29(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25088
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 32)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 3.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 6.0, tl.float32)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp2 * tmp13
    tl.store(in_out_ptr0 + (x2), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3c/c3c6roplvzgtp4m2pe7ajsdyhiizo7y4m2ptk76pgwd3xsmw5vpp.py
# Topologically Sorted Source Nodes: [input_53, batch_norm_36, x2_9, x_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_36 => add_91, add_92, mul_78, mul_79, rsqrt_36, sub_36, unsqueeze_316, unsqueeze_317, unsqueeze_318, unsqueeze_319, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323
#   input_53 => add_89, add_90, mul_76, mul_77, rsqrt_35, sub_35, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311, unsqueeze_312, unsqueeze_313, unsqueeze_314, unsqueeze_315
#   x2_9 => add_93
#   x_18 => add_94
# Graph fragment:
#   %convolution_26 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=convolution_26]
#   %arg176_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg176_1]
#   %arg177_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg177_1]
#   %arg178_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %arg179_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg179_1]
#   %add_88 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_88]
#   %arg180_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %arg181_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg181_1]
#   %arg182_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %add_93 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_93]
#   %add_76 : Tensor "f32[1, 20, 28, 28][15680, 1, 560, 20]cuda:0" = PlaceHolder[target=add_76]
#   %unsqueeze_308 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg176_1, -1), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_309), kwargs = {})
#   %add_89 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg177_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_89,), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, -1), kwargs = {})
#   %mul_76 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_311), kwargs = {})
#   %unsqueeze_312 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg178_1, -1), kwargs = {})
#   %unsqueeze_313 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_312, -1), kwargs = {})
#   %mul_77 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_76, %unsqueeze_313), kwargs = {})
#   %unsqueeze_314 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg179_1, -1), kwargs = {})
#   %unsqueeze_315 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_314, -1), kwargs = {})
#   %add_90 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_77, %unsqueeze_315), kwargs = {})
#   %unsqueeze_316 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg180_1, -1), kwargs = {})
#   %unsqueeze_317 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_316, -1), kwargs = {})
#   %sub_36 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_88, %unsqueeze_317), kwargs = {})
#   %add_91 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg181_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_91,), kwargs = {})
#   %unsqueeze_318 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_319 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_318, -1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_319), kwargs = {})
#   %unsqueeze_320 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %mul_79 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_78, %unsqueeze_321), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg183_1, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %add_92 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %unsqueeze_323), kwargs = {})
#   %add_93 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_90, %add_92), kwargs = {})
#   %add_94 : Tensor "f32[1, 20, 28, 28][15680, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_93, %add_76), kwargs = {})
#   return %add_93,%add_94
triton_poi_fused__native_batch_norm_legit_no_training_add_30 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 314240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 15680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/to/ctotmgwn4sczheerzijlgxw6ziedj67mf2rkcgdktszeqp22le5w.py
# Topologically Sorted Source Nodes: [input_55, input_56], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_55 => add_95, add_96, mul_80, mul_81, rsqrt_37, sub_37, unsqueeze_324, unsqueeze_325, unsqueeze_326, unsqueeze_327, unsqueeze_328, unsqueeze_329, unsqueeze_330, unsqueeze_331
#   input_56 => relu_13
# Graph fragment:
#   %convolution_27 : Tensor "f32[1, 60, 28, 28][47040, 1, 1680, 60]cuda:0" = PlaceHolder[target=convolution_27]
#   %arg185_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %arg186_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg186_1]
#   %arg187_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg187_1]
#   %arg188_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg188_1]
#   %unsqueeze_324 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_27, %unsqueeze_325), kwargs = {})
#   %add_95 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg186_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_95,), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_327), kwargs = {})
#   %unsqueeze_328 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_329 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_328, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_329), kwargs = {})
#   %unsqueeze_330 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg188_1, -1), kwargs = {})
#   %unsqueeze_331 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_330, -1), kwargs = {})
#   %add_96 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_331), kwargs = {})
#   %relu_13 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_96,), kwargs = {})
#   return %relu_13
triton_poi_fused__native_batch_norm_legit_no_training_relu_31 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_31', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 565440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_31(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 47040
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 60)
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


# kernel path: /workspace/work/survey/cache/7v/c7v3mgnxal5d7clplxigpkjriwkoxdl2d3zkylx7p3zhif2m7ezk.py
# Topologically Sorted Source Nodes: [input_64], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_64 => add_111, add_112, mul_94, mul_95, rsqrt_44, sub_44, unsqueeze_380, unsqueeze_381, unsqueeze_382, unsqueeze_383, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387
# Graph fragment:
#   %convolution_32 : Tensor "f32[1, 20, 14, 14][3920, 1, 280, 20]cuda:0" = PlaceHolder[target=convolution_32]
#   %arg218_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %arg220_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg220_1]
#   %arg221_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg221_1]
#   %unsqueeze_380 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, -1), kwargs = {})
#   %unsqueeze_381 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_380, -1), kwargs = {})
#   %sub_44 : Tensor "f32[1, 20, 14, 14][3920, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_32, %unsqueeze_381), kwargs = {})
#   %add_111 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg219_1, 1e-05), kwargs = {})
#   %rsqrt_44 : Tensor "f32[20][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %unsqueeze_382 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_44, -1), kwargs = {})
#   %unsqueeze_383 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_382, -1), kwargs = {})
#   %mul_94 : Tensor "f32[1, 20, 14, 14][3920, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %unsqueeze_383), kwargs = {})
#   %unsqueeze_384 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %mul_95 : Tensor "f32[1, 20, 14, 14][3920, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_94, %unsqueeze_385), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[20, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg221_1, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[20, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %add_112 : Tensor "f32[1, 20, 14, 14][3920, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %unsqueeze_387), kwargs = {})
#   return %add_112
triton_poi_fused__native_batch_norm_legit_no_training_32 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 47360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3920
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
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


# kernel path: /workspace/work/survey/cache/wp/cwp7mkodkamzjeqvy6zd523uceogvgm3uaiacskcnbprccx7hi3b.py
# Topologically Sorted Source Nodes: [input_58, batch_norm_39, x2_10, x_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_39 => add_100, add_99, mul_84, mul_85, rsqrt_39, sub_39, unsqueeze_340, unsqueeze_341, unsqueeze_342, unsqueeze_343, unsqueeze_344, unsqueeze_345, unsqueeze_346, unsqueeze_347
#   input_58 => add_97, add_98, mul_82, mul_83, rsqrt_38, sub_38, unsqueeze_332, unsqueeze_333, unsqueeze_334, unsqueeze_335, unsqueeze_336, unsqueeze_337, unsqueeze_338, unsqueeze_339
#   x2_10 => add_101
#   x_19 => relu_14
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 60, 28, 28][47040, 1, 1680, 60]cuda:0" = PlaceHolder[target=convolution_28]
#   %arg190_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg190_1]
#   %arg191_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg191_1]
#   %arg192_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg192_1]
#   %arg193_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg193_1]
#   %relu_13 : Tensor "f32[1, 60, 28, 28][47040, 1, 1680, 60]cuda:0" = PlaceHolder[target=relu_13]
#   %arg194_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg194_1]
#   %arg195_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg195_1]
#   %arg196_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg196_1]
#   %arg197_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg197_1]
#   %add_101 : Tensor "f32[1, 60, 28, 28][47040, 1, 1680, 60]cuda:0" = PlaceHolder[target=add_101]
#   %unsqueeze_332 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg190_1, -1), kwargs = {})
#   %unsqueeze_333 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_332, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_333), kwargs = {})
#   %add_97 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg191_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_97,), kwargs = {})
#   %unsqueeze_334 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_335 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_334, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_335), kwargs = {})
#   %unsqueeze_336 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg192_1, -1), kwargs = {})
#   %unsqueeze_337 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_336, -1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_337), kwargs = {})
#   %unsqueeze_338 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg193_1, -1), kwargs = {})
#   %unsqueeze_339 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_338, -1), kwargs = {})
#   %add_98 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_339), kwargs = {})
#   %unsqueeze_340 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg194_1, -1), kwargs = {})
#   %unsqueeze_341 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_340, -1), kwargs = {})
#   %sub_39 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_13, %unsqueeze_341), kwargs = {})
#   %add_99 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg195_1, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_99,), kwargs = {})
#   %unsqueeze_342 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_39, -1), kwargs = {})
#   %unsqueeze_343 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_342, -1), kwargs = {})
#   %mul_84 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_343), kwargs = {})
#   %unsqueeze_344 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg196_1, -1), kwargs = {})
#   %unsqueeze_345 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_344, -1), kwargs = {})
#   %mul_85 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %unsqueeze_345), kwargs = {})
#   %unsqueeze_346 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg197_1, -1), kwargs = {})
#   %unsqueeze_347 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_346, -1), kwargs = {})
#   %add_100 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %unsqueeze_347), kwargs = {})
#   %add_101 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_98, %add_100), kwargs = {})
#   %relu_14 : Tensor "f32[1, 60, 28, 28][47040, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_101,), kwargs = {})
#   return %add_101,%relu_14
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 754560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 47040
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 60)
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


# kernel path: /workspace/work/survey/cache/lr/clr3bbexogjep3xiw6ykhbi2q62r2t6ofcjdytpxevvhvdxjcble.py
# Topologically Sorted Source Nodes: [x_21], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_21 => add_102, add_103, mul_86, mul_87, rsqrt_40, sub_40, unsqueeze_348, unsqueeze_349, unsqueeze_350, unsqueeze_351, unsqueeze_352, unsqueeze_353, unsqueeze_354, unsqueeze_355
# Graph fragment:
#   %convolution_29 : Tensor "f32[1, 60, 14, 14][11760, 1, 840, 60]cuda:0" = PlaceHolder[target=convolution_29]
#   %arg199_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg199_1]
#   %arg200_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg200_1]
#   %arg201_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg201_1]
#   %arg202_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg202_1]
#   %unsqueeze_348 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg199_1, -1), kwargs = {})
#   %unsqueeze_349 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_348, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_349), kwargs = {})
#   %add_102 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg200_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_102,), kwargs = {})
#   %unsqueeze_350 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_351 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_350, -1), kwargs = {})
#   %mul_86 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_351), kwargs = {})
#   %unsqueeze_352 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, -1), kwargs = {})
#   %unsqueeze_353 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_352, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %unsqueeze_353), kwargs = {})
#   %unsqueeze_354 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg202_1, -1), kwargs = {})
#   %unsqueeze_355 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_354, -1), kwargs = {})
#   %add_103 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_355), kwargs = {})
#   return %add_103
triton_poi_fused__native_batch_norm_legit_no_training_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 142080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 60)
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


# kernel path: /workspace/work/survey/cache/gp/cgp72e5wnpd4hbt5dbgv6tx3vaw2lf6f4aihbs3tkhd37dpujhsf.py
# Topologically Sorted Source Nodes: [input_60], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_60 => add_104, add_105, mul_88, mul_89, rsqrt_41, sub_41, unsqueeze_356, unsqueeze_357, unsqueeze_358, unsqueeze_359, unsqueeze_360, unsqueeze_361, unsqueeze_362, unsqueeze_363
# Graph fragment:
#   %convolution_30 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=convolution_30]
#   %arg204_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg204_1]
#   %arg205_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %arg206_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg206_1]
#   %arg207_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg207_1]
#   %unsqueeze_356 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg204_1, -1), kwargs = {})
#   %unsqueeze_357 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_356, -1), kwargs = {})
#   %sub_41 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %unsqueeze_357), kwargs = {})
#   %add_104 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg205_1, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_104,), kwargs = {})
#   %unsqueeze_358 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_41, -1), kwargs = {})
#   %unsqueeze_359 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_358, -1), kwargs = {})
#   %mul_88 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %unsqueeze_359), kwargs = {})
#   %unsqueeze_360 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg206_1, -1), kwargs = {})
#   %unsqueeze_361 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_360, -1), kwargs = {})
#   %mul_89 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_88, %unsqueeze_361), kwargs = {})
#   %unsqueeze_362 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, -1), kwargs = {})
#   %unsqueeze_363 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_362, -1), kwargs = {})
#   %add_105 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_363), kwargs = {})
#   return %add_105
triton_poi_fused__native_batch_norm_legit_no_training_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 94720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7840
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


# kernel path: /workspace/work/survey/cache/eq/ceqo4hsxxewe35s5rlbt3uvpfkry3dggbyldap2pmqrjmqjv5xq2.py
# Topologically Sorted Source Nodes: [input_62, batch_norm_43, x2_11, input_66, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_43 => add_108, add_109, mul_92, mul_93, rsqrt_43, sub_43, unsqueeze_372, unsqueeze_373, unsqueeze_374, unsqueeze_375, unsqueeze_376, unsqueeze_377, unsqueeze_378, unsqueeze_379
#   input_62 => add_106, add_107, mul_90, mul_91, rsqrt_42, sub_42, unsqueeze_364, unsqueeze_365, unsqueeze_366, unsqueeze_367, unsqueeze_368, unsqueeze_369, unsqueeze_370, unsqueeze_371
#   input_66 => add_113, add_114, mul_96, mul_97, rsqrt_45, sub_45, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391, unsqueeze_392, unsqueeze_393, unsqueeze_394, unsqueeze_395
#   x2_11 => add_110
#   x_22 => add_115
# Graph fragment:
#   %convolution_31 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=convolution_31]
#   %arg209_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg209_1]
#   %arg210_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg210_1]
#   %arg211_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg211_1]
#   %arg212_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %add_105 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=add_105]
#   %arg213_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %arg214_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg214_1]
#   %arg215_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg215_1]
#   %arg216_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg216_1]
#   %add_110 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=add_110]
#   %convolution_33 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=convolution_33]
#   %arg223_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %arg224_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg224_1]
#   %arg225_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %arg226_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg226_1]
#   %unsqueeze_364 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg209_1, -1), kwargs = {})
#   %unsqueeze_365 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_364, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_31, %unsqueeze_365), kwargs = {})
#   %add_106 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg210_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_106,), kwargs = {})
#   %unsqueeze_366 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_367 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_366, -1), kwargs = {})
#   %mul_90 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_367), kwargs = {})
#   %unsqueeze_368 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg211_1, -1), kwargs = {})
#   %unsqueeze_369 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_368, -1), kwargs = {})
#   %mul_91 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_90, %unsqueeze_369), kwargs = {})
#   %unsqueeze_370 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, -1), kwargs = {})
#   %unsqueeze_371 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_370, -1), kwargs = {})
#   %add_107 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_91, %unsqueeze_371), kwargs = {})
#   %unsqueeze_372 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg213_1, -1), kwargs = {})
#   %unsqueeze_373 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_372, -1), kwargs = {})
#   %sub_43 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_105, %unsqueeze_373), kwargs = {})
#   %add_108 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg214_1, 1e-05), kwargs = {})
#   %rsqrt_43 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_108,), kwargs = {})
#   %unsqueeze_374 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_43, -1), kwargs = {})
#   %unsqueeze_375 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_374, -1), kwargs = {})
#   %mul_92 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %unsqueeze_375), kwargs = {})
#   %unsqueeze_376 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg215_1, -1), kwargs = {})
#   %unsqueeze_377 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_376, -1), kwargs = {})
#   %mul_93 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_92, %unsqueeze_377), kwargs = {})
#   %unsqueeze_378 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg216_1, -1), kwargs = {})
#   %unsqueeze_379 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_378, -1), kwargs = {})
#   %add_109 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_379), kwargs = {})
#   %add_110 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_107, %add_109), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg223_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %sub_45 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %unsqueeze_389), kwargs = {})
#   %add_113 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg224_1, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_113,), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_45, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %mul_96 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %unsqueeze_391), kwargs = {})
#   %unsqueeze_392 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, -1), kwargs = {})
#   %unsqueeze_393 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_392, -1), kwargs = {})
#   %mul_97 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %unsqueeze_393), kwargs = {})
#   %unsqueeze_394 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg226_1, -1), kwargs = {})
#   %unsqueeze_395 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_394, -1), kwargs = {})
#   %add_114 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %unsqueeze_395), kwargs = {})
#   %add_115 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_110, %add_114), kwargs = {})
#   return %add_110,%add_115
triton_poi_fused__native_batch_norm_legit_no_training_add_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 158720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7840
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
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp26 = tmp24 - tmp25
    tmp28 = tmp27 + tmp4
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp26 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tmp23 + tmp34
    tl.store(in_out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ej/cejacuxxv3ndspm42miardb2a65veu7i5nrnoeqayf6toxernn27.py
# Topologically Sorted Source Nodes: [input_68, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_68 => add_116, add_117, mul_98, mul_99, rsqrt_46, sub_46, unsqueeze_396, unsqueeze_397, unsqueeze_398, unsqueeze_399, unsqueeze_400, unsqueeze_401, unsqueeze_402, unsqueeze_403
#   input_69 => relu_15
# Graph fragment:
#   %convolution_34 : Tensor "f32[1, 52, 14, 14][10192, 1, 728, 52]cuda:0" = PlaceHolder[target=convolution_34]
#   %arg228_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg228_1]
#   %arg229_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %arg230_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg230_1]
#   %arg231_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %unsqueeze_396 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg228_1, -1), kwargs = {})
#   %unsqueeze_397 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_396, -1), kwargs = {})
#   %sub_46 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_397), kwargs = {})
#   %add_116 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg229_1, 1e-05), kwargs = {})
#   %rsqrt_46 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_116,), kwargs = {})
#   %unsqueeze_398 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_46, -1), kwargs = {})
#   %unsqueeze_399 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_398, -1), kwargs = {})
#   %mul_98 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %unsqueeze_399), kwargs = {})
#   %unsqueeze_400 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg230_1, -1), kwargs = {})
#   %unsqueeze_401 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_400, -1), kwargs = {})
#   %mul_99 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, %unsqueeze_401), kwargs = {})
#   %unsqueeze_402 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg231_1, -1), kwargs = {})
#   %unsqueeze_403 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_402, -1), kwargs = {})
#   %add_117 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %unsqueeze_403), kwargs = {})
#   %relu_15 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_117,), kwargs = {})
#   return %relu_15
triton_poi_fused__native_batch_norm_legit_no_training_relu_37 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 123136}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 52)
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


# kernel path: /workspace/work/survey/cache/uz/cuz3uksrr4v5mcsmbec2ztbmuddou2q7zyozbfu2ywmrwvrw6pij.py
# Topologically Sorted Source Nodes: [input_71, batch_norm_48, x2_12, x_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_48 => add_120, add_121, mul_102, mul_103, rsqrt_48, sub_48, unsqueeze_412, unsqueeze_413, unsqueeze_414, unsqueeze_415, unsqueeze_416, unsqueeze_417, unsqueeze_418, unsqueeze_419
#   input_71 => add_118, add_119, mul_100, mul_101, rsqrt_47, sub_47, unsqueeze_404, unsqueeze_405, unsqueeze_406, unsqueeze_407, unsqueeze_408, unsqueeze_409, unsqueeze_410, unsqueeze_411
#   x2_12 => add_122
#   x_23 => relu_16
# Graph fragment:
#   %convolution_35 : Tensor "f32[1, 52, 14, 14][10192, 1, 728, 52]cuda:0" = PlaceHolder[target=convolution_35]
#   %arg233_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg233_1]
#   %arg234_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg234_1]
#   %arg235_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg235_1]
#   %arg236_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %relu_15 : Tensor "f32[1, 52, 14, 14][10192, 1, 728, 52]cuda:0" = PlaceHolder[target=relu_15]
#   %arg237_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %arg238_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %arg239_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %arg240_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %add_122 : Tensor "f32[1, 52, 14, 14][10192, 1, 728, 52]cuda:0" = PlaceHolder[target=add_122]
#   %unsqueeze_404 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg233_1, -1), kwargs = {})
#   %unsqueeze_405 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_404, -1), kwargs = {})
#   %sub_47 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_405), kwargs = {})
#   %add_118 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg234_1, 1e-05), kwargs = {})
#   %rsqrt_47 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
#   %unsqueeze_406 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_47, -1), kwargs = {})
#   %unsqueeze_407 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_406, -1), kwargs = {})
#   %mul_100 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %unsqueeze_407), kwargs = {})
#   %unsqueeze_408 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg235_1, -1), kwargs = {})
#   %unsqueeze_409 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_408, -1), kwargs = {})
#   %mul_101 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_100, %unsqueeze_409), kwargs = {})
#   %unsqueeze_410 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg236_1, -1), kwargs = {})
#   %unsqueeze_411 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_410, -1), kwargs = {})
#   %add_119 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_411), kwargs = {})
#   %unsqueeze_412 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg237_1, -1), kwargs = {})
#   %unsqueeze_413 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_412, -1), kwargs = {})
#   %sub_48 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_15, %unsqueeze_413), kwargs = {})
#   %add_120 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg238_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[52][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_120,), kwargs = {})
#   %unsqueeze_414 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_415 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_414, -1), kwargs = {})
#   %mul_102 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_415), kwargs = {})
#   %unsqueeze_416 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_417 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_416, -1), kwargs = {})
#   %mul_103 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_102, %unsqueeze_417), kwargs = {})
#   %unsqueeze_418 : Tensor "f32[52, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg240_1, -1), kwargs = {})
#   %unsqueeze_419 : Tensor "f32[52, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_418, -1), kwargs = {})
#   %add_121 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_103, %unsqueeze_419), kwargs = {})
#   %add_122 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_119, %add_121), kwargs = {})
#   %relu_16 : Tensor "f32[1, 52, 14, 14][10192, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_122,), kwargs = {})
#   return %add_122,%relu_16
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 164736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 52)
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


# kernel path: /workspace/work/survey/cache/j7/cj7utt6fhy774obnhsu7mz3eb3f6wjbhmx46bbgsmujr47jbeo5p.py
# Topologically Sorted Source Nodes: [input_75, batch_norm_51, x2_13, x_24], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_51 => add_127, add_128, mul_108, mul_109, rsqrt_51, sub_51, unsqueeze_436, unsqueeze_437, unsqueeze_438, unsqueeze_439, unsqueeze_440, unsqueeze_441, unsqueeze_442, unsqueeze_443
#   input_75 => add_125, add_126, mul_106, mul_107, rsqrt_50, sub_50, unsqueeze_428, unsqueeze_429, unsqueeze_430, unsqueeze_431, unsqueeze_432, unsqueeze_433, unsqueeze_434, unsqueeze_435
#   x2_13 => add_129
#   x_24 => add_130
# Graph fragment:
#   %convolution_37 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=convolution_37]
#   %arg247_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %arg248_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg248_1]
#   %arg249_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg249_1]
#   %arg250_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %add_124 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=add_124]
#   %arg251_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg251_1]
#   %arg252_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg252_1]
#   %arg253_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg253_1]
#   %arg254_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg254_1]
#   %add_129 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=add_129]
#   %add_115 : Tensor "f32[1, 40, 14, 14][7840, 1, 560, 40]cuda:0" = PlaceHolder[target=add_115]
#   %unsqueeze_428 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg247_1, -1), kwargs = {})
#   %unsqueeze_429 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_428, -1), kwargs = {})
#   %sub_50 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %unsqueeze_429), kwargs = {})
#   %add_125 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg248_1, 1e-05), kwargs = {})
#   %rsqrt_50 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_125,), kwargs = {})
#   %unsqueeze_430 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_50, -1), kwargs = {})
#   %unsqueeze_431 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_430, -1), kwargs = {})
#   %mul_106 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_50, %unsqueeze_431), kwargs = {})
#   %unsqueeze_432 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg249_1, -1), kwargs = {})
#   %unsqueeze_433 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_432, -1), kwargs = {})
#   %mul_107 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_106, %unsqueeze_433), kwargs = {})
#   %unsqueeze_434 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg250_1, -1), kwargs = {})
#   %unsqueeze_435 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_434, -1), kwargs = {})
#   %add_126 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_107, %unsqueeze_435), kwargs = {})
#   %unsqueeze_436 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg251_1, -1), kwargs = {})
#   %unsqueeze_437 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_436, -1), kwargs = {})
#   %sub_51 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_124, %unsqueeze_437), kwargs = {})
#   %add_127 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg252_1, 1e-05), kwargs = {})
#   %rsqrt_51 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_127,), kwargs = {})
#   %unsqueeze_438 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_51, -1), kwargs = {})
#   %unsqueeze_439 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_438, -1), kwargs = {})
#   %mul_108 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_51, %unsqueeze_439), kwargs = {})
#   %unsqueeze_440 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg253_1, -1), kwargs = {})
#   %unsqueeze_441 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_440, -1), kwargs = {})
#   %mul_109 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_108, %unsqueeze_441), kwargs = {})
#   %unsqueeze_442 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg254_1, -1), kwargs = {})
#   %unsqueeze_443 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_442, -1), kwargs = {})
#   %add_128 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_109, %unsqueeze_443), kwargs = {})
#   %add_129 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_126, %add_128), kwargs = {})
#   %add_130 : Tensor "f32[1, 40, 14, 14][7840, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_129, %add_115), kwargs = {})
#   return %add_129,%add_130
triton_poi_fused__native_batch_norm_legit_no_training_add_39 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_39', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 158080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7840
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
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/og/cogmox2gkpafj2jqzzax7v6fkkaoi2k3haiifz6nbm26x635m5g6.py
# Topologically Sorted Source Nodes: [input_77, input_78], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_77 => add_131, add_132, mul_110, mul_111, rsqrt_52, sub_52, unsqueeze_444, unsqueeze_445, unsqueeze_446, unsqueeze_447, unsqueeze_448, unsqueeze_449, unsqueeze_450, unsqueeze_451
#   input_78 => relu_17
# Graph fragment:
#   %convolution_38 : Tensor "f32[1, 60, 14, 14][11760, 1, 840, 60]cuda:0" = PlaceHolder[target=convolution_38]
#   %arg256_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg256_1]
#   %arg257_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg257_1]
#   %arg258_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg258_1]
#   %arg259_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg259_1]
#   %unsqueeze_444 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg256_1, -1), kwargs = {})
#   %unsqueeze_445 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_444, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_38, %unsqueeze_445), kwargs = {})
#   %add_131 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg257_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_131,), kwargs = {})
#   %unsqueeze_446 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_447 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_446, -1), kwargs = {})
#   %mul_110 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_447), kwargs = {})
#   %unsqueeze_448 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg258_1, -1), kwargs = {})
#   %unsqueeze_449 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_448, -1), kwargs = {})
#   %mul_111 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_110, %unsqueeze_449), kwargs = {})
#   %unsqueeze_450 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg259_1, -1), kwargs = {})
#   %unsqueeze_451 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_450, -1), kwargs = {})
#   %add_132 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_111, %unsqueeze_451), kwargs = {})
#   %relu_17 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_132,), kwargs = {})
#   return %relu_17
triton_poi_fused__native_batch_norm_legit_no_training_relu_40 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 142080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_40(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 60)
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


# kernel path: /workspace/work/survey/cache/yp/cypcdl6rcxfr3f3oooa35suxqibcqtpvj3gu3pcwu4en5m47osqt.py
# Topologically Sorted Source Nodes: [input_80, batch_norm_54, x2_14, x_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_54 => add_135, add_136, mul_114, mul_115, rsqrt_54, sub_54, unsqueeze_460, unsqueeze_461, unsqueeze_462, unsqueeze_463, unsqueeze_464, unsqueeze_465, unsqueeze_466, unsqueeze_467
#   input_80 => add_133, add_134, mul_112, mul_113, rsqrt_53, sub_53, unsqueeze_452, unsqueeze_453, unsqueeze_454, unsqueeze_455, unsqueeze_456, unsqueeze_457, unsqueeze_458, unsqueeze_459
#   x2_14 => add_137
#   x_25 => relu_18
# Graph fragment:
#   %convolution_39 : Tensor "f32[1, 60, 14, 14][11760, 1, 840, 60]cuda:0" = PlaceHolder[target=convolution_39]
#   %arg261_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg261_1]
#   %arg262_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg262_1]
#   %arg263_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg263_1]
#   %arg264_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg264_1]
#   %relu_17 : Tensor "f32[1, 60, 14, 14][11760, 1, 840, 60]cuda:0" = PlaceHolder[target=relu_17]
#   %arg265_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg265_1]
#   %arg266_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg266_1]
#   %arg267_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg267_1]
#   %arg268_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg268_1]
#   %add_137 : Tensor "f32[1, 60, 14, 14][11760, 1, 840, 60]cuda:0" = PlaceHolder[target=add_137]
#   %unsqueeze_452 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg261_1, -1), kwargs = {})
#   %unsqueeze_453 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_452, -1), kwargs = {})
#   %sub_53 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_39, %unsqueeze_453), kwargs = {})
#   %add_133 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg262_1, 1e-05), kwargs = {})
#   %rsqrt_53 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_133,), kwargs = {})
#   %unsqueeze_454 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_53, -1), kwargs = {})
#   %unsqueeze_455 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_454, -1), kwargs = {})
#   %mul_112 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_53, %unsqueeze_455), kwargs = {})
#   %unsqueeze_456 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg263_1, -1), kwargs = {})
#   %unsqueeze_457 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_456, -1), kwargs = {})
#   %mul_113 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_112, %unsqueeze_457), kwargs = {})
#   %unsqueeze_458 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg264_1, -1), kwargs = {})
#   %unsqueeze_459 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_458, -1), kwargs = {})
#   %add_134 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_113, %unsqueeze_459), kwargs = {})
#   %unsqueeze_460 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg265_1, -1), kwargs = {})
#   %unsqueeze_461 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_460, -1), kwargs = {})
#   %sub_54 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_17, %unsqueeze_461), kwargs = {})
#   %add_135 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg266_1, 1e-05), kwargs = {})
#   %rsqrt_54 : Tensor "f32[60][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_135,), kwargs = {})
#   %unsqueeze_462 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_54, -1), kwargs = {})
#   %unsqueeze_463 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_462, -1), kwargs = {})
#   %mul_114 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_54, %unsqueeze_463), kwargs = {})
#   %unsqueeze_464 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg267_1, -1), kwargs = {})
#   %unsqueeze_465 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_464, -1), kwargs = {})
#   %mul_115 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_114, %unsqueeze_465), kwargs = {})
#   %unsqueeze_466 : Tensor "f32[60, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg268_1, -1), kwargs = {})
#   %unsqueeze_467 : Tensor "f32[60, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_466, -1), kwargs = {})
#   %add_136 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_115, %unsqueeze_467), kwargs = {})
#   %add_137 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_134, %add_136), kwargs = {})
#   %relu_18 : Tensor "f32[1, 60, 14, 14][11760, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_137,), kwargs = {})
#   return %add_137,%relu_18
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 190080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 60)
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


# kernel path: /workspace/work/survey/cache/ox/cox4kpranqo4qgzux56hi3ettro7opc74epjcr5aczfy52lnspwp.py
# Topologically Sorted Source Nodes: [input_95, input_96], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_95 => add_161, add_162, mul_134, mul_135, rsqrt_64, sub_64, unsqueeze_540, unsqueeze_541, unsqueeze_542, unsqueeze_543, unsqueeze_544, unsqueeze_545, unsqueeze_546, unsqueeze_547
#   input_96 => relu_21
# Graph fragment:
#   %convolution_46 : Tensor "f32[1, 120, 14, 14][23520, 1, 1680, 120]cuda:0" = PlaceHolder[target=convolution_46]
#   %arg312_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg312_1]
#   %arg313_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg313_1]
#   %arg314_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg314_1]
#   %arg315_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg315_1]
#   %unsqueeze_540 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg312_1, -1), kwargs = {})
#   %unsqueeze_541 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_540, -1), kwargs = {})
#   %sub_64 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_46, %unsqueeze_541), kwargs = {})
#   %add_161 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg313_1, 1e-05), kwargs = {})
#   %rsqrt_64 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_161,), kwargs = {})
#   %unsqueeze_542 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_64, -1), kwargs = {})
#   %unsqueeze_543 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_542, -1), kwargs = {})
#   %mul_134 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_64, %unsqueeze_543), kwargs = {})
#   %unsqueeze_544 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg314_1, -1), kwargs = {})
#   %unsqueeze_545 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_544, -1), kwargs = {})
#   %mul_135 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_134, %unsqueeze_545), kwargs = {})
#   %unsqueeze_546 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg315_1, -1), kwargs = {})
#   %unsqueeze_547 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_546, -1), kwargs = {})
#   %add_162 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_135, %unsqueeze_547), kwargs = {})
#   %relu_21 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_162,), kwargs = {})
#   return %relu_21
triton_poi_fused__native_batch_norm_legit_no_training_relu_42 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 284160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 23520
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 120)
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


# kernel path: /workspace/work/survey/cache/yq/cyqhfjwh3kq3zpnantsou7n25rbdpcumjnh4abhwsnhqercbrcwo.py
# Topologically Sorted Source Nodes: [input_98, batch_norm_66, x2_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_66 => add_165, add_166, mul_138, mul_139, rsqrt_66, sub_66, unsqueeze_556, unsqueeze_557, unsqueeze_558, unsqueeze_559, unsqueeze_560, unsqueeze_561, unsqueeze_562, unsqueeze_563
#   input_98 => add_163, add_164, mul_136, mul_137, rsqrt_65, sub_65, unsqueeze_548, unsqueeze_549, unsqueeze_550, unsqueeze_551, unsqueeze_552, unsqueeze_553, unsqueeze_554, unsqueeze_555
#   x2_18 => add_167
# Graph fragment:
#   %convolution_47 : Tensor "f32[1, 120, 14, 14][23520, 1, 1680, 120]cuda:0" = PlaceHolder[target=convolution_47]
#   %arg317_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg317_1]
#   %arg318_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg318_1]
#   %arg319_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg319_1]
#   %arg320_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg320_1]
#   %relu_21 : Tensor "f32[1, 120, 14, 14][23520, 1, 1680, 120]cuda:0" = PlaceHolder[target=relu_21]
#   %arg321_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg321_1]
#   %arg322_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg322_1]
#   %arg323_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg323_1]
#   %arg324_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg324_1]
#   %unsqueeze_548 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg317_1, -1), kwargs = {})
#   %unsqueeze_549 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_548, -1), kwargs = {})
#   %sub_65 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_47, %unsqueeze_549), kwargs = {})
#   %add_163 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg318_1, 1e-05), kwargs = {})
#   %rsqrt_65 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_163,), kwargs = {})
#   %unsqueeze_550 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_65, -1), kwargs = {})
#   %unsqueeze_551 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_550, -1), kwargs = {})
#   %mul_136 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_65, %unsqueeze_551), kwargs = {})
#   %unsqueeze_552 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg319_1, -1), kwargs = {})
#   %unsqueeze_553 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_552, -1), kwargs = {})
#   %mul_137 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_136, %unsqueeze_553), kwargs = {})
#   %unsqueeze_554 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg320_1, -1), kwargs = {})
#   %unsqueeze_555 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_554, -1), kwargs = {})
#   %add_164 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_137, %unsqueeze_555), kwargs = {})
#   %unsqueeze_556 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg321_1, -1), kwargs = {})
#   %unsqueeze_557 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_556, -1), kwargs = {})
#   %sub_66 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_21, %unsqueeze_557), kwargs = {})
#   %add_165 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg322_1, 1e-05), kwargs = {})
#   %rsqrt_66 : Tensor "f32[120][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_165,), kwargs = {})
#   %unsqueeze_558 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_66, -1), kwargs = {})
#   %unsqueeze_559 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_558, -1), kwargs = {})
#   %mul_138 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_66, %unsqueeze_559), kwargs = {})
#   %unsqueeze_560 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg323_1, -1), kwargs = {})
#   %unsqueeze_561 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_560, -1), kwargs = {})
#   %mul_139 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_138, %unsqueeze_561), kwargs = {})
#   %unsqueeze_562 : Tensor "f32[120, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg324_1, -1), kwargs = {})
#   %unsqueeze_563 : Tensor "f32[120, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_562, -1), kwargs = {})
#   %add_166 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_139, %unsqueeze_563), kwargs = {})
#   %add_167 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_164, %add_166), kwargs = {})
#   return %add_167
triton_poi_fused__native_batch_norm_legit_no_training_add_43 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 380160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_43(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 23520
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 120)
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
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4h/c4hrggvhpsyfpp2x26yciptmza6zapff6yeqlqtxvbgitrkdceia.py
# Topologically Sorted Source Nodes: [x_29, x_se_8], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_29 => relu_22
#   x_se_8 => mean_2
# Graph fragment:
#   %add_167 : Tensor "f32[1, 120, 14, 14][23520, 1, 1680, 120]cuda:0" = PlaceHolder[target=add_167]
#   %relu_22 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_167,), kwargs = {})
#   %mean_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_22, [2, 3], True), kwargs = {})
#   return %buf122
triton_red_fused_mean_relu_44 = async_compile.triton('triton_red_fused_mean_relu_44', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_relu_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 96000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_relu_44(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 120)
    x1 = xindex // 120
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_2 + 11760*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 0, tl.int32)
        tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mo/cmomqxg7fm2lumwrfdycpp7oyajimpulh6czlvyx5w3pc4avpk4o.py
# Topologically Sorted Source Nodes: [x_29, x_se_8], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_29 => relu_22
#   x_se_8 => mean_2
# Graph fragment:
#   %buf122 : Tensor "f32[1, 120, 1, 1, 2][240, 1, 240, 240, 120]cuda:0" = PlaceHolder[target=buf122]
#   %relu_22 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_167,), kwargs = {})
#   %mean_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_22, [2, 3], True), kwargs = {})
#   return %buf123
triton_per_fused_mean_relu_45 = async_compile.triton('triton_per_fused_mean_relu_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 128, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_relu_45', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1920, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_relu_45(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 120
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
    tmp0 = tl.load(in_ptr0 + (x0 + 120*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sx/csxk37h5ldifqnrme3hgp6bbaotn64e5ybb64xg4rxlje3t6eonk.py
# Topologically Sorted Source Nodes: [x_29, x_se_8, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_9 => view_13
#   getitem_8 => unsqueeze_564
#   mul_6 => mul_140
#   v_4 => view_12
#   x_29 => relu_22
#   x_se_8 => mean_2
#   y_8 => sum_5
# Graph fragment:
#   %buf123 : Tensor "f32[1, 120, 1, 1][120, 1, 120, 120]cuda:0" = PlaceHolder[target=buf123]
#   %arg325_1 : Tensor "f32[32, 120, 1, 1][120, 1, 1, 1]cuda:0" = PlaceHolder[target=arg325_1]
#   %relu_22 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_167,), kwargs = {})
#   %mean_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_22, [2, 3], True), kwargs = {})
#   %view_12 : Tensor "f32[1, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_2, [1, 120]), kwargs = {})
#   %unsqueeze_564 : Tensor "f32[1, 1, 120][120, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_12, 1), kwargs = {})
#   %view_13 : Tensor "f32[32, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg325_1, [32, 120]), kwargs = {})
#   %mul_140 : Tensor "f32[1, 32, 120][3840, 120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_564, %view_13), kwargs = {})
#   %sum_5 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_140, [-1]), kwargs = {})
#   return %sum_5
triton_per_fused_mean_mul_relu_sum_unsqueeze_view_46 = async_compile.triton('triton_per_fused_mean_mul_relu_sum_unsqueeze_view_46', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_relu_sum_unsqueeze_view_46', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 256, 'r0_': 15840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_relu_sum_unsqueeze_view_46(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 120*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 196.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x6/cx6tpvc4shu2m5tkipilcs563syzgl7jlvrhz2ff2elcnq6exugc.py
# Topologically Sorted Source Nodes: [y_9, x_se_9, x_se_10, mul_7, flatten_11, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_11 => view_16
#   mul_7 => mul_141, unsqueeze_573, unsqueeze_574, unsqueeze_575, view_17
#   x_se_10 => relu_23, squeeze_4, squeeze_5
#   x_se_9 => unsqueeze_565, unsqueeze_566
#   y_10 => sum_6
#   y_9 => add_168
# Graph fragment:
#   %sum_5 : Tensor "f32[1, 32][32, 1]cuda:0" = PlaceHolder[target=sum_5]
#   %arg326_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[120, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=arg327_1]
#   %add_168 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_5, %arg326_1), kwargs = {})
#   %unsqueeze_565 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_168, 2), kwargs = {})
#   %unsqueeze_566 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_565, 3), kwargs = {})
#   %relu_23 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_566,), kwargs = {})
#   %squeeze_4 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%relu_23, 3), kwargs = {})
#   %squeeze_5 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_4, 2), kwargs = {})
#   %unsqueeze_573 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_5, 2), kwargs = {})
#   %unsqueeze_574 : Tensor "f32[1, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_573, 3), kwargs = {})
#   %view_17 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_574, [1, 32]), kwargs = {})
#   %unsqueeze_575 : Tensor "f32[1, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_17, 1), kwargs = {})
#   %view_16 : Tensor "f32[120, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg327_1, [120, 32]), kwargs = {})
#   %mul_141 : Tensor "f32[1, 120, 32][3840, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_575, %view_16), kwargs = {})
#   %sum_6 : Tensor "f32[1, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_141, [-1]), kwargs = {})
#   return %sum_6
triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_47 = async_compile.triton('triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_47', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 960, 'r0_': 15616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_47(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 120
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
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kn/cknilygaxiosrpyo7r4espmnof52xcrm5omeimmgdkfe3qh4ypvp.py
# Topologically Sorted Source Nodes: [x_29, y_11, x_se_11, hardsigmoid_2, x_30], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid_2 => add_170, clamp_max_2, clamp_min_2, div_2
#   x_29 => relu_22
#   x_30 => mul_142
#   x_se_11 => unsqueeze_576, unsqueeze_577
#   y_11 => add_169
# Graph fragment:
#   %add_167 : Tensor "f32[1, 120, 14, 14][23520, 1, 1680, 120]cuda:0" = PlaceHolder[target=add_167]
#   %sum_6 : Tensor "f32[1, 120][120, 1]cuda:0" = PlaceHolder[target=sum_6]
#   %arg328_1 : Tensor "f32[120][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %relu_22 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_167,), kwargs = {})
#   %add_169 : Tensor "f32[1, 120][120, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_6, %arg328_1), kwargs = {})
#   %unsqueeze_576 : Tensor "f32[1, 120, 1][120, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_169, 2), kwargs = {})
#   %unsqueeze_577 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_576, 3), kwargs = {})
#   %add_170 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_577, 3), kwargs = {})
#   %clamp_min_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_170, 0), kwargs = {})
#   %clamp_max_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_2, 6), kwargs = {})
#   %div_2 : Tensor "f32[1, 120, 1, 1][120, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_2, 6), kwargs = {})
#   %mul_142 : Tensor "f32[1, 120, 14, 14][23520, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_22, %div_2), kwargs = {})
#   return %mul_142
triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_48 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 283200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_48(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 23520
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 120)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 3.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 6.0, tl.float32)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp2 * tmp13
    tl.store(in_out_ptr0 + (x2), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pe/cpe745plg3eyf2wqskdkgjv4qg45gakufjh5x7o2jtz2oxz2gw6z.py
# Topologically Sorted Source Nodes: [input_100], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_100 => add_171, add_172, mul_143, mul_144, rsqrt_67, sub_67, unsqueeze_578, unsqueeze_579, unsqueeze_580, unsqueeze_581, unsqueeze_582, unsqueeze_583, unsqueeze_584, unsqueeze_585
# Graph fragment:
#   %convolution_48 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=convolution_48]
#   %arg330_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg330_1]
#   %arg331_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg331_1]
#   %arg332_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg332_1]
#   %arg333_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg333_1]
#   %unsqueeze_578 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg330_1, -1), kwargs = {})
#   %unsqueeze_579 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_578, -1), kwargs = {})
#   %sub_67 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_579), kwargs = {})
#   %add_171 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg331_1, 1e-05), kwargs = {})
#   %rsqrt_67 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_171,), kwargs = {})
#   %unsqueeze_580 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_67, -1), kwargs = {})
#   %unsqueeze_581 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_580, -1), kwargs = {})
#   %mul_143 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_67, %unsqueeze_581), kwargs = {})
#   %unsqueeze_582 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg332_1, -1), kwargs = {})
#   %unsqueeze_583 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_582, -1), kwargs = {})
#   %mul_144 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_143, %unsqueeze_583), kwargs = {})
#   %unsqueeze_584 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg333_1, -1), kwargs = {})
#   %unsqueeze_585 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_584, -1), kwargs = {})
#   %add_172 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_144, %unsqueeze_585), kwargs = {})
#   return %add_172
triton_poi_fused__native_batch_norm_legit_no_training_49 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_49', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_49', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 132608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_49(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10976
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 56)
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


# kernel path: /workspace/work/survey/cache/or/corrtv6uatjz37wtz7ymdwv4akx2a2xqblqbsrzdl4xo6gjls5pq.py
# Topologically Sorted Source Nodes: [input_102, batch_norm_69, x2_19, input_106, x_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_69 => add_175, add_176, mul_147, mul_148, rsqrt_69, sub_69, unsqueeze_594, unsqueeze_595, unsqueeze_596, unsqueeze_597, unsqueeze_598, unsqueeze_599, unsqueeze_600, unsqueeze_601
#   input_102 => add_173, add_174, mul_145, mul_146, rsqrt_68, sub_68, unsqueeze_586, unsqueeze_587, unsqueeze_588, unsqueeze_589, unsqueeze_590, unsqueeze_591, unsqueeze_592, unsqueeze_593
#   input_106 => add_180, add_181, mul_151, mul_152, rsqrt_71, sub_71, unsqueeze_610, unsqueeze_611, unsqueeze_612, unsqueeze_613, unsqueeze_614, unsqueeze_615, unsqueeze_616, unsqueeze_617
#   x2_19 => add_177
#   x_31 => add_182
# Graph fragment:
#   %convolution_49 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=convolution_49]
#   %arg335_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg335_1]
#   %arg336_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg336_1]
#   %arg337_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg337_1]
#   %arg338_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg338_1]
#   %add_172 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=add_172]
#   %arg339_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg339_1]
#   %arg340_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg340_1]
#   %arg341_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg341_1]
#   %arg342_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg342_1]
#   %add_177 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=add_177]
#   %convolution_51 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=convolution_51]
#   %arg349_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg349_1]
#   %arg350_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg350_1]
#   %arg351_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg351_1]
#   %arg352_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg352_1]
#   %unsqueeze_586 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg335_1, -1), kwargs = {})
#   %unsqueeze_587 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_586, -1), kwargs = {})
#   %sub_68 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_49, %unsqueeze_587), kwargs = {})
#   %add_173 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg336_1, 1e-05), kwargs = {})
#   %rsqrt_68 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_173,), kwargs = {})
#   %unsqueeze_588 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_68, -1), kwargs = {})
#   %unsqueeze_589 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_588, -1), kwargs = {})
#   %mul_145 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_68, %unsqueeze_589), kwargs = {})
#   %unsqueeze_590 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg337_1, -1), kwargs = {})
#   %unsqueeze_591 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_590, -1), kwargs = {})
#   %mul_146 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_145, %unsqueeze_591), kwargs = {})
#   %unsqueeze_592 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg338_1, -1), kwargs = {})
#   %unsqueeze_593 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_592, -1), kwargs = {})
#   %add_174 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_146, %unsqueeze_593), kwargs = {})
#   %unsqueeze_594 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg339_1, -1), kwargs = {})
#   %unsqueeze_595 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_594, -1), kwargs = {})
#   %sub_69 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_172, %unsqueeze_595), kwargs = {})
#   %add_175 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg340_1, 1e-05), kwargs = {})
#   %rsqrt_69 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_175,), kwargs = {})
#   %unsqueeze_596 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_69, -1), kwargs = {})
#   %unsqueeze_597 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_596, -1), kwargs = {})
#   %mul_147 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_69, %unsqueeze_597), kwargs = {})
#   %unsqueeze_598 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg341_1, -1), kwargs = {})
#   %unsqueeze_599 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_598, -1), kwargs = {})
#   %mul_148 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_147, %unsqueeze_599), kwargs = {})
#   %unsqueeze_600 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg342_1, -1), kwargs = {})
#   %unsqueeze_601 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_600, -1), kwargs = {})
#   %add_176 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_148, %unsqueeze_601), kwargs = {})
#   %add_177 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_174, %add_176), kwargs = {})
#   %unsqueeze_610 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg349_1, -1), kwargs = {})
#   %unsqueeze_611 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_610, -1), kwargs = {})
#   %sub_71 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_51, %unsqueeze_611), kwargs = {})
#   %add_180 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg350_1, 1e-05), kwargs = {})
#   %rsqrt_71 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_180,), kwargs = {})
#   %unsqueeze_612 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_71, -1), kwargs = {})
#   %unsqueeze_613 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_612, -1), kwargs = {})
#   %mul_151 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_71, %unsqueeze_613), kwargs = {})
#   %unsqueeze_614 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg351_1, -1), kwargs = {})
#   %unsqueeze_615 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_614, -1), kwargs = {})
#   %mul_152 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_151, %unsqueeze_615), kwargs = {})
#   %unsqueeze_616 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg352_1, -1), kwargs = {})
#   %unsqueeze_617 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_616, -1), kwargs = {})
#   %add_181 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_152, %unsqueeze_617), kwargs = {})
#   %add_182 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_177, %add_181), kwargs = {})
#   return %add_177,%add_182
triton_poi_fused__native_batch_norm_legit_no_training_add_50 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 222208}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10976
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 56)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp26 = tmp24 - tmp25
    tmp28 = tmp27 + tmp4
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp26 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tmp23 + tmp34
    tl.store(in_out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ph/cphabxba64nz33dgtcgc357yg2toxbfwqnnbjfsgxnrhtouaie2q.py
# Topologically Sorted Source Nodes: [input_108, input_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_108 => add_183, add_184, mul_153, mul_154, rsqrt_72, sub_72, unsqueeze_618, unsqueeze_619, unsqueeze_620, unsqueeze_621, unsqueeze_622, unsqueeze_623, unsqueeze_624, unsqueeze_625
#   input_109 => relu_24
# Graph fragment:
#   %convolution_52 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=convolution_52]
#   %arg354_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg354_1]
#   %arg355_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg355_1]
#   %arg356_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg356_1]
#   %arg357_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg357_1]
#   %unsqueeze_618 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg354_1, -1), kwargs = {})
#   %unsqueeze_619 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_618, -1), kwargs = {})
#   %sub_72 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_52, %unsqueeze_619), kwargs = {})
#   %add_183 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg355_1, 1e-05), kwargs = {})
#   %rsqrt_72 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_183,), kwargs = {})
#   %unsqueeze_620 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_72, -1), kwargs = {})
#   %unsqueeze_621 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_620, -1), kwargs = {})
#   %mul_153 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_72, %unsqueeze_621), kwargs = {})
#   %unsqueeze_622 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg356_1, -1), kwargs = {})
#   %unsqueeze_623 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_622, -1), kwargs = {})
#   %mul_154 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_153, %unsqueeze_623), kwargs = {})
#   %unsqueeze_624 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg357_1, -1), kwargs = {})
#   %unsqueeze_625 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_624, -1), kwargs = {})
#   %add_184 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_154, %unsqueeze_625), kwargs = {})
#   %relu_24 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_184,), kwargs = {})
#   return %relu_24
triton_poi_fused__native_batch_norm_legit_no_training_relu_51 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_51', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 397824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32928
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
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


# kernel path: /workspace/work/survey/cache/zw/czwk7pxit4zamf3mn5j423zkyvr4haotwmapu4kilwagjjrgsbzn.py
# Topologically Sorted Source Nodes: [input_111, batch_norm_74, x2_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_74 => add_187, add_188, mul_157, mul_158, rsqrt_74, sub_74, unsqueeze_634, unsqueeze_635, unsqueeze_636, unsqueeze_637, unsqueeze_638, unsqueeze_639, unsqueeze_640, unsqueeze_641
#   input_111 => add_185, add_186, mul_155, mul_156, rsqrt_73, sub_73, unsqueeze_626, unsqueeze_627, unsqueeze_628, unsqueeze_629, unsqueeze_630, unsqueeze_631, unsqueeze_632, unsqueeze_633
#   x2_20 => add_189
# Graph fragment:
#   %convolution_53 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=convolution_53]
#   %arg359_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg359_1]
#   %arg360_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg360_1]
#   %arg361_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg361_1]
#   %arg362_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg362_1]
#   %relu_24 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=relu_24]
#   %arg363_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg363_1]
#   %arg364_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg364_1]
#   %arg365_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg365_1]
#   %arg366_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg366_1]
#   %unsqueeze_626 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg359_1, -1), kwargs = {})
#   %unsqueeze_627 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_626, -1), kwargs = {})
#   %sub_73 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_53, %unsqueeze_627), kwargs = {})
#   %add_185 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg360_1, 1e-05), kwargs = {})
#   %rsqrt_73 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_185,), kwargs = {})
#   %unsqueeze_628 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_73, -1), kwargs = {})
#   %unsqueeze_629 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_628, -1), kwargs = {})
#   %mul_155 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_73, %unsqueeze_629), kwargs = {})
#   %unsqueeze_630 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg361_1, -1), kwargs = {})
#   %unsqueeze_631 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_630, -1), kwargs = {})
#   %mul_156 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_155, %unsqueeze_631), kwargs = {})
#   %unsqueeze_632 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg362_1, -1), kwargs = {})
#   %unsqueeze_633 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_632, -1), kwargs = {})
#   %add_186 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_156, %unsqueeze_633), kwargs = {})
#   %unsqueeze_634 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg363_1, -1), kwargs = {})
#   %unsqueeze_635 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_634, -1), kwargs = {})
#   %sub_74 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_24, %unsqueeze_635), kwargs = {})
#   %add_187 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg364_1, 1e-05), kwargs = {})
#   %rsqrt_74 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_187,), kwargs = {})
#   %unsqueeze_636 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_74, -1), kwargs = {})
#   %unsqueeze_637 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_636, -1), kwargs = {})
#   %mul_157 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_74, %unsqueeze_637), kwargs = {})
#   %unsqueeze_638 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg365_1, -1), kwargs = {})
#   %unsqueeze_639 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_638, -1), kwargs = {})
#   %mul_158 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_157, %unsqueeze_639), kwargs = {})
#   %unsqueeze_640 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg366_1, -1), kwargs = {})
#   %unsqueeze_641 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_640, -1), kwargs = {})
#   %add_188 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_158, %unsqueeze_641), kwargs = {})
#   %add_189 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_186, %add_188), kwargs = {})
#   return %add_189
triton_poi_fused__native_batch_norm_legit_no_training_add_52 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 532224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32928
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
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
    tl.store(in_out_ptr0 + (x2), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zi/czi7popors2dvgvckerufallyigjawsgdhvefb4rihrud4j5ebml.py
# Topologically Sorted Source Nodes: [x_32, x_se_12], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_32 => relu_25
#   x_se_12 => mean_3
# Graph fragment:
#   %add_189 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=add_189]
#   %relu_25 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_189,), kwargs = {})
#   %mean_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_25, [2, 3], True), kwargs = {})
#   return %buf139
triton_red_fused_mean_relu_53 = async_compile.triton('triton_red_fused_mean_relu_53', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_relu_53', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 134400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_relu_53(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 336
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 168)
    x1 = xindex // 168
    _tmp4 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 168*r0_2 + 16464*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.full([1, 1], 0, tl.int32)
        tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp5 = _tmp4 + tmp3
        _tmp4 = tl.where(r0_mask & xmask, tmp5, _tmp4)
    tmp4 = tl.sum(_tmp4, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/a6/ca6o7ybdnhsa5yot7a2bs6bqjbprf7txeiilmaferyfwkivey7zt.py
# Topologically Sorted Source Nodes: [x_32, x_se_12], Original ATen: [aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_32 => relu_25
#   x_se_12 => mean_3
# Graph fragment:
#   %buf139 : Tensor "f32[1, 168, 1, 1, 2][336, 1, 336, 336, 168]cuda:0" = PlaceHolder[target=buf139]
#   %relu_25 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_189,), kwargs = {})
#   %mean_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_25, [2, 3], True), kwargs = {})
#   return %buf140
triton_per_fused_mean_relu_54 = async_compile.triton('triton_per_fused_mean_relu_54', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_relu_54', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2688, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_relu_54(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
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
    tmp0 = tl.load(in_ptr0 + (x0 + 168*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lp/clpj4rv3x6rpg2czczuft2uqi3jsyfdefbw4yiufgixe6wfs5mnv.py
# Topologically Sorted Source Nodes: [x_32, x_se_12, v_6, getitem_12, flatten_13, mul_9, y_12], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_13 => view_19
#   getitem_12 => unsqueeze_642
#   mul_9 => mul_159
#   v_6 => view_18
#   x_32 => relu_25
#   x_se_12 => mean_3
#   y_12 => sum_7
# Graph fragment:
#   %buf140 : Tensor "f32[1, 168, 1, 1][168, 1, 168, 168]cuda:0" = PlaceHolder[target=buf140]
#   %arg367_1 : Tensor "f32[44, 168, 1, 1][168, 1, 1, 1]cuda:0" = PlaceHolder[target=arg367_1]
#   %relu_25 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_189,), kwargs = {})
#   %mean_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_25, [2, 3], True), kwargs = {})
#   %view_18 : Tensor "f32[1, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_3, [1, 168]), kwargs = {})
#   %unsqueeze_642 : Tensor "f32[1, 1, 168][168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_18, 1), kwargs = {})
#   %view_19 : Tensor "f32[44, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg367_1, [44, 168]), kwargs = {})
#   %mul_159 : Tensor "f32[1, 44, 168][7392, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_642, %view_19), kwargs = {})
#   %sum_7 : Tensor "f32[1, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_159, [-1]), kwargs = {})
#   return %sum_7
triton_per_fused_mean_mul_relu_sum_unsqueeze_view_55 = async_compile.triton('triton_per_fused_mean_mul_relu_sum_unsqueeze_view_55', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_relu_sum_unsqueeze_view_55', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 352, 'r0_': 30240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_relu_sum_unsqueeze_view_55(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 44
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 196.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l7/cl7o7x5szpqbhm7y53y2u6n642xgnb2rz3m3mcp6t3wotoioglee.py
# Topologically Sorted Source Nodes: [y_13, x_se_13, x_se_14, mul_10, flatten_15, y_14], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_15 => view_22
#   mul_10 => mul_160, unsqueeze_651, unsqueeze_652, unsqueeze_653, view_23
#   x_se_13 => unsqueeze_643, unsqueeze_644
#   x_se_14 => relu_26, squeeze_6, squeeze_7
#   y_13 => add_190
#   y_14 => sum_8
# Graph fragment:
#   %sum_7 : Tensor "f32[1, 44][44, 1]cuda:0" = PlaceHolder[target=sum_7]
#   %arg368_1 : Tensor "f32[44][1]cuda:0" = PlaceHolder[target=arg368_1]
#   %arg369_1 : Tensor "f32[168, 44, 1, 1][44, 1, 1, 1]cuda:0" = PlaceHolder[target=arg369_1]
#   %add_190 : Tensor "f32[1, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_7, %arg368_1), kwargs = {})
#   %unsqueeze_643 : Tensor "f32[1, 44, 1][44, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_190, 2), kwargs = {})
#   %unsqueeze_644 : Tensor "f32[1, 44, 1, 1][44, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_643, 3), kwargs = {})
#   %relu_26 : Tensor "f32[1, 44, 1, 1][44, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_644,), kwargs = {})
#   %squeeze_6 : Tensor "f32[1, 44, 1][44, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%relu_26, 3), kwargs = {})
#   %squeeze_7 : Tensor "f32[1, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_6, 2), kwargs = {})
#   %unsqueeze_651 : Tensor "f32[1, 44, 1][44, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_7, 2), kwargs = {})
#   %unsqueeze_652 : Tensor "f32[1, 44, 1, 1][44, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_651, 3), kwargs = {})
#   %view_23 : Tensor "f32[1, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_652, [1, 44]), kwargs = {})
#   %unsqueeze_653 : Tensor "f32[1, 1, 44][44, 44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_23, 1), kwargs = {})
#   %view_22 : Tensor "f32[168, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg369_1, [168, 44]), kwargs = {})
#   %mul_160 : Tensor "f32[1, 168, 44][7392, 44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_653, %view_22), kwargs = {})
#   %sum_8 : Tensor "f32[1, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_160, [-1]), kwargs = {})
#   return %sum_8
triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56 = async_compile.triton('triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1344, 'r0_': 29920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
    r0_numel = 44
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
    tmp5 = tl.load(in_ptr2 + (r0_1 + 44*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ae/caenoanavko75xv4w6dhndoodcqwcgvlhcgatkv26fc4zzggycri.py
# Topologically Sorted Source Nodes: [x_32, y_15, x_se_15, hardsigmoid_3, x_33], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid_3 => add_192, clamp_max_3, clamp_min_3, div_3
#   x_32 => relu_25
#   x_33 => mul_161
#   x_se_15 => unsqueeze_654, unsqueeze_655
#   y_15 => add_191
# Graph fragment:
#   %add_189 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=add_189]
#   %sum_8 : Tensor "f32[1, 168][168, 1]cuda:0" = PlaceHolder[target=sum_8]
#   %arg370_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg370_1]
#   %relu_25 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_189,), kwargs = {})
#   %add_191 : Tensor "f32[1, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_8, %arg370_1), kwargs = {})
#   %unsqueeze_654 : Tensor "f32[1, 168, 1][168, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_191, 2), kwargs = {})
#   %unsqueeze_655 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_654, 3), kwargs = {})
#   %add_192 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_655, 3), kwargs = {})
#   %clamp_min_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_192, 0), kwargs = {})
#   %clamp_max_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_3, 6), kwargs = {})
#   %div_3 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_3, 6), kwargs = {})
#   %mul_161 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_25, %div_3), kwargs = {})
#   return %mul_161
triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_57 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_57', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_57', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 396480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_57(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32928
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 3.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 6.0, tl.float32)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp2 * tmp13
    tl.store(in_out_ptr0 + (x2), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dy/cdyr27suesexwcvc77igisap22lpvemmenhrgrdar5rb3w3q73qa.py
# Topologically Sorted Source Nodes: [input_115, batch_norm_77, x2_21, x_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_77 => add_197, add_198, mul_166, mul_167, rsqrt_77, sub_77, unsqueeze_672, unsqueeze_673, unsqueeze_674, unsqueeze_675, unsqueeze_676, unsqueeze_677, unsqueeze_678, unsqueeze_679
#   input_115 => add_195, add_196, mul_164, mul_165, rsqrt_76, sub_76, unsqueeze_664, unsqueeze_665, unsqueeze_666, unsqueeze_667, unsqueeze_668, unsqueeze_669, unsqueeze_670, unsqueeze_671
#   x2_21 => add_199
#   x_34 => add_200
# Graph fragment:
#   %convolution_55 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=convolution_55]
#   %arg377_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg377_1]
#   %arg378_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg378_1]
#   %arg379_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg379_1]
#   %arg380_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg380_1]
#   %add_194 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=add_194]
#   %arg381_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg381_1]
#   %arg382_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg382_1]
#   %arg383_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg383_1]
#   %arg384_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg384_1]
#   %add_199 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=add_199]
#   %add_182 : Tensor "f32[1, 56, 14, 14][10976, 1, 784, 56]cuda:0" = PlaceHolder[target=add_182]
#   %unsqueeze_664 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg377_1, -1), kwargs = {})
#   %unsqueeze_665 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_664, -1), kwargs = {})
#   %sub_76 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_55, %unsqueeze_665), kwargs = {})
#   %add_195 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg378_1, 1e-05), kwargs = {})
#   %rsqrt_76 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_195,), kwargs = {})
#   %unsqueeze_666 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_76, -1), kwargs = {})
#   %unsqueeze_667 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_666, -1), kwargs = {})
#   %mul_164 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_76, %unsqueeze_667), kwargs = {})
#   %unsqueeze_668 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg379_1, -1), kwargs = {})
#   %unsqueeze_669 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_668, -1), kwargs = {})
#   %mul_165 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_164, %unsqueeze_669), kwargs = {})
#   %unsqueeze_670 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg380_1, -1), kwargs = {})
#   %unsqueeze_671 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_670, -1), kwargs = {})
#   %add_196 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_165, %unsqueeze_671), kwargs = {})
#   %unsqueeze_672 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg381_1, -1), kwargs = {})
#   %unsqueeze_673 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_672, -1), kwargs = {})
#   %sub_77 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_194, %unsqueeze_673), kwargs = {})
#   %add_197 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg382_1, 1e-05), kwargs = {})
#   %rsqrt_77 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_197,), kwargs = {})
#   %unsqueeze_674 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_77, -1), kwargs = {})
#   %unsqueeze_675 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_674, -1), kwargs = {})
#   %mul_166 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_77, %unsqueeze_675), kwargs = {})
#   %unsqueeze_676 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg383_1, -1), kwargs = {})
#   %unsqueeze_677 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_676, -1), kwargs = {})
#   %mul_167 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_166, %unsqueeze_677), kwargs = {})
#   %unsqueeze_678 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg384_1, -1), kwargs = {})
#   %unsqueeze_679 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_678, -1), kwargs = {})
#   %add_198 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_167, %unsqueeze_679), kwargs = {})
#   %add_199 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_196, %add_198), kwargs = {})
#   %add_200 : Tensor "f32[1, 56, 14, 14][10976, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_199, %add_182), kwargs = {})
#   return %add_199,%add_200
triton_poi_fused__native_batch_norm_legit_no_training_add_58 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_58', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_58', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 221312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_58(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10976
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 56)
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
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bm/cbmfbgvanapsi2pxzvtkszoainsnbmqqgd7llsvw5jo4dzzvvsdv.py
# Topologically Sorted Source Nodes: [input_126], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_126 => add_220, add_221, mul_185, mul_186, rsqrt_85, sub_85, unsqueeze_750, unsqueeze_751, unsqueeze_752, unsqueeze_753, unsqueeze_754, unsqueeze_755, unsqueeze_756, unsqueeze_757
# Graph fragment:
#   %convolution_61 : Tensor "f32[1, 56, 7, 7][2744, 1, 392, 56]cuda:0" = PlaceHolder[target=convolution_61]
#   %arg423_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg423_1]
#   %arg424_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg424_1]
#   %arg425_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg425_1]
#   %arg426_1 : Tensor "f32[56][1]cuda:0" = PlaceHolder[target=arg426_1]
#   %unsqueeze_750 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg423_1, -1), kwargs = {})
#   %unsqueeze_751 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_750, -1), kwargs = {})
#   %sub_85 : Tensor "f32[1, 56, 7, 7][2744, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_61, %unsqueeze_751), kwargs = {})
#   %add_220 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg424_1, 1e-05), kwargs = {})
#   %rsqrt_85 : Tensor "f32[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_220,), kwargs = {})
#   %unsqueeze_752 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_85, -1), kwargs = {})
#   %unsqueeze_753 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_752, -1), kwargs = {})
#   %mul_185 : Tensor "f32[1, 56, 7, 7][2744, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_85, %unsqueeze_753), kwargs = {})
#   %unsqueeze_754 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg425_1, -1), kwargs = {})
#   %unsqueeze_755 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_754, -1), kwargs = {})
#   %mul_186 : Tensor "f32[1, 56, 7, 7][2744, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_185, %unsqueeze_755), kwargs = {})
#   %unsqueeze_756 : Tensor "f32[56, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg426_1, -1), kwargs = {})
#   %unsqueeze_757 : Tensor "f32[56, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_756, -1), kwargs = {})
#   %add_221 : Tensor "f32[1, 56, 7, 7][2744, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_186, %unsqueeze_757), kwargs = {})
#   return %add_221
triton_poi_fused__native_batch_norm_legit_no_training_59 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_59', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_59', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 33824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_59(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2744
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 56)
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


# kernel path: /workspace/work/survey/cache/i4/ci4p5qjlgnu6adhmg5jmyxq4hrkql6fhifieauccmiubys2kriwa.py
# Topologically Sorted Source Nodes: [input_120, batch_norm_80, x2_22, x_35], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_80 => add_205, add_206, mul_172, mul_173, rsqrt_80, sub_80, unsqueeze_696, unsqueeze_697, unsqueeze_698, unsqueeze_699, unsqueeze_700, unsqueeze_701, unsqueeze_702, unsqueeze_703
#   input_120 => add_203, add_204, mul_170, mul_171, rsqrt_79, sub_79, unsqueeze_688, unsqueeze_689, unsqueeze_690, unsqueeze_691, unsqueeze_692, unsqueeze_693, unsqueeze_694, unsqueeze_695
#   x2_22 => add_207
#   x_35 => relu_28
# Graph fragment:
#   %convolution_57 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=convolution_57]
#   %arg391_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg391_1]
#   %arg392_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg392_1]
#   %arg393_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg393_1]
#   %arg394_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg394_1]
#   %relu_27 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=relu_27]
#   %arg395_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg395_1]
#   %arg396_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg396_1]
#   %arg397_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg397_1]
#   %arg398_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg398_1]
#   %add_207 : Tensor "f32[1, 168, 14, 14][32928, 1, 2352, 168]cuda:0" = PlaceHolder[target=add_207]
#   %unsqueeze_688 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg391_1, -1), kwargs = {})
#   %unsqueeze_689 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_688, -1), kwargs = {})
#   %sub_79 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_57, %unsqueeze_689), kwargs = {})
#   %add_203 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg392_1, 1e-05), kwargs = {})
#   %rsqrt_79 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_203,), kwargs = {})
#   %unsqueeze_690 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_79, -1), kwargs = {})
#   %unsqueeze_691 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_690, -1), kwargs = {})
#   %mul_170 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_79, %unsqueeze_691), kwargs = {})
#   %unsqueeze_692 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg393_1, -1), kwargs = {})
#   %unsqueeze_693 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_692, -1), kwargs = {})
#   %mul_171 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_170, %unsqueeze_693), kwargs = {})
#   %unsqueeze_694 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg394_1, -1), kwargs = {})
#   %unsqueeze_695 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_694, -1), kwargs = {})
#   %add_204 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_171, %unsqueeze_695), kwargs = {})
#   %unsqueeze_696 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg395_1, -1), kwargs = {})
#   %unsqueeze_697 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_696, -1), kwargs = {})
#   %sub_80 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_27, %unsqueeze_697), kwargs = {})
#   %add_205 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg396_1, 1e-05), kwargs = {})
#   %rsqrt_80 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_205,), kwargs = {})
#   %unsqueeze_698 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_80, -1), kwargs = {})
#   %unsqueeze_699 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_698, -1), kwargs = {})
#   %mul_172 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_80, %unsqueeze_699), kwargs = {})
#   %unsqueeze_700 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg397_1, -1), kwargs = {})
#   %unsqueeze_701 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_700, -1), kwargs = {})
#   %mul_173 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_172, %unsqueeze_701), kwargs = {})
#   %unsqueeze_702 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg398_1, -1), kwargs = {})
#   %unsqueeze_703 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_702, -1), kwargs = {})
#   %add_206 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_173, %unsqueeze_703), kwargs = {})
#   %add_207 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_204, %add_206), kwargs = {})
#   %relu_28 : Tensor "f32[1, 168, 14, 14][32928, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_207,), kwargs = {})
#   return %add_207,%relu_28
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_60 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_60', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 532224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_60(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32928
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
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


# kernel path: /workspace/work/survey/cache/tm/ctm7czqpf2bliq4bbjooguwfyc75dbvfv25rwrk6ktnu5472rius.py
# Topologically Sorted Source Nodes: [x_37, x_se_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.mean]
# Source node to ATen node mapping:
#   x_37 => add_208, add_209, mul_174, mul_175, rsqrt_81, sub_81, unsqueeze_704, unsqueeze_705, unsqueeze_706, unsqueeze_707, unsqueeze_708, unsqueeze_709, unsqueeze_710, unsqueeze_711
#   x_se_16 => mean_4
# Graph fragment:
#   %convolution_58 : Tensor "f32[1, 168, 7, 7][8232, 1, 1176, 168]cuda:0" = PlaceHolder[target=convolution_58]
#   %arg400_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg400_1]
#   %arg401_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg401_1]
#   %arg402_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg402_1]
#   %arg403_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg403_1]
#   %add_209 : Tensor "f32[1, 168, 7, 7][8232, 1, 1176, 168]cuda:0" = PlaceHolder[target=add_209]
#   %unsqueeze_704 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg400_1, -1), kwargs = {})
#   %unsqueeze_705 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_704, -1), kwargs = {})
#   %sub_81 : Tensor "f32[1, 168, 7, 7][8232, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_58, %unsqueeze_705), kwargs = {})
#   %add_208 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg401_1, 1e-05), kwargs = {})
#   %rsqrt_81 : Tensor "f32[168][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_208,), kwargs = {})
#   %unsqueeze_706 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_81, -1), kwargs = {})
#   %unsqueeze_707 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_706, -1), kwargs = {})
#   %mul_174 : Tensor "f32[1, 168, 7, 7][8232, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_81, %unsqueeze_707), kwargs = {})
#   %unsqueeze_708 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg402_1, -1), kwargs = {})
#   %unsqueeze_709 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_708, -1), kwargs = {})
#   %mul_175 : Tensor "f32[1, 168, 7, 7][8232, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_174, %unsqueeze_709), kwargs = {})
#   %unsqueeze_710 : Tensor "f32[168, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg403_1, -1), kwargs = {})
#   %unsqueeze_711 : Tensor "f32[168, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_710, -1), kwargs = {})
#   %add_209 : Tensor "f32[1, 168, 7, 7][8232, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_175, %unsqueeze_711), kwargs = {})
#   %mean_4 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_209, [2, 3], True), kwargs = {})
#   return %add_209,%buf156
triton_per_fused__native_batch_norm_legit_no_training_mean_61 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_61', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_61', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 102816, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_61(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 168*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (x0 + 168*r0_1), tmp11, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hy/chykv7t7eafakuoq57y6p5wia3tgjkzj7nxylob53vvxcrtjzj2o.py
# Topologically Sorted Source Nodes: [x_se_16, v_8, getitem_16, flatten_17, mul_12, y_16], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_17 => view_25
#   getitem_16 => unsqueeze_712
#   mul_12 => mul_176
#   v_8 => view_24
#   x_se_16 => mean_4
#   y_16 => sum_9
# Graph fragment:
#   %buf156 : Tensor "f32[1, 168, 1, 1][168, 1, 168, 168]cuda:0" = PlaceHolder[target=buf156]
#   %arg404_1 : Tensor "f32[44, 168, 1, 1][168, 1, 1, 1]cuda:0" = PlaceHolder[target=arg404_1]
#   %mean_4 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_209, [2, 3], True), kwargs = {})
#   %view_24 : Tensor "f32[1, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_4, [1, 168]), kwargs = {})
#   %unsqueeze_712 : Tensor "f32[1, 1, 168][168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_24, 1), kwargs = {})
#   %view_25 : Tensor "f32[44, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg404_1, [44, 168]), kwargs = {})
#   %mul_176 : Tensor "f32[1, 44, 168][7392, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_712, %view_25), kwargs = {})
#   %sum_9 : Tensor "f32[1, 44][44, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_176, [-1]), kwargs = {})
#   return %sum_9
triton_per_fused_mean_mul_sum_unsqueeze_view_62 = async_compile.triton('triton_per_fused_mean_mul_sum_unsqueeze_view_62', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_sum_unsqueeze_view_62', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 352, 'r0_': 30240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_sum_unsqueeze_view_62(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 44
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rj/crjzanszzn3tk4jnqtsnzt7fymlxsfxnhwlfinjcawmcljtxlut4.py
# Topologically Sorted Source Nodes: [y_19, x_se_19, hardsigmoid_4, x_38], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid_4 => add_212, clamp_max_4, clamp_min_4, div_4
#   x_38 => mul_178
#   x_se_19 => unsqueeze_724, unsqueeze_725
#   y_19 => add_211
# Graph fragment:
#   %add_209 : Tensor "f32[1, 168, 7, 7][8232, 1, 1176, 168]cuda:0" = PlaceHolder[target=add_209]
#   %sum_10 : Tensor "f32[1, 168][168, 1]cuda:0" = PlaceHolder[target=sum_10]
#   %arg407_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg407_1]
#   %add_211 : Tensor "f32[1, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_10, %arg407_1), kwargs = {})
#   %unsqueeze_724 : Tensor "f32[1, 168, 1][168, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_211, 2), kwargs = {})
#   %unsqueeze_725 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_724, 3), kwargs = {})
#   %add_212 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_725, 3), kwargs = {})
#   %clamp_min_4 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_212, 0), kwargs = {})
#   %clamp_max_4 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_4, 6), kwargs = {})
#   %div_4 : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_4, 6), kwargs = {})
#   %mul_178 : Tensor "f32[1, 168, 7, 7][8232, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_209, %div_4), kwargs = {})
#   return %mul_178
triton_poi_fused_add_hardsigmoid_mul_unsqueeze_63 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_unsqueeze_63', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_unsqueeze_63', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 100128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_unsqueeze_63(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8232
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tl.full([1], 3.0, tl.float32)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 0.0, tl.float32)
    tmp7 = tl.maximum(tmp5, tmp6, tl.PropagateNan.ALL)
    tmp8 = tl.full([1], 6.0, tl.float32)
    tmp9 = tl.minimum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp12 = tmp0 * tmp11
    tl.store(in_out_ptr0 + (x2), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bw/cbwzextqbu5bvjrh3yimki4rbdjq2v5n36cut23mselhl3x7y54y.py
# Topologically Sorted Source Nodes: [input_122], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_122 => add_213, add_214, mul_179, mul_180, rsqrt_82, sub_82, unsqueeze_726, unsqueeze_727, unsqueeze_728, unsqueeze_729, unsqueeze_730, unsqueeze_731, unsqueeze_732, unsqueeze_733
# Graph fragment:
#   %convolution_59 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=convolution_59]
#   %arg409_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg409_1]
#   %arg410_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg410_1]
#   %arg411_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg411_1]
#   %arg412_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg412_1]
#   %unsqueeze_726 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg409_1, -1), kwargs = {})
#   %unsqueeze_727 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_726, -1), kwargs = {})
#   %sub_82 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_59, %unsqueeze_727), kwargs = {})
#   %add_213 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg410_1, 1e-05), kwargs = {})
#   %rsqrt_82 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_213,), kwargs = {})
#   %unsqueeze_728 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_82, -1), kwargs = {})
#   %unsqueeze_729 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_728, -1), kwargs = {})
#   %mul_179 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_82, %unsqueeze_729), kwargs = {})
#   %unsqueeze_730 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg411_1, -1), kwargs = {})
#   %unsqueeze_731 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_730, -1), kwargs = {})
#   %mul_180 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_179, %unsqueeze_731), kwargs = {})
#   %unsqueeze_732 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg412_1, -1), kwargs = {})
#   %unsqueeze_733 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_732, -1), kwargs = {})
#   %add_214 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_180, %unsqueeze_733), kwargs = {})
#   return %add_214
triton_poi_fused__native_batch_norm_legit_no_training_64 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_64', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_64', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 48320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_64(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3920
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


# kernel path: /workspace/work/survey/cache/2d/c2d43uyi4xwq2lhigltlphdhypqqmantwp74ytx3ghl65qdwconh.py
# Topologically Sorted Source Nodes: [input_124, batch_norm_84, x2_23, input_128, x_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_84 => add_217, add_218, mul_183, mul_184, rsqrt_84, sub_84, unsqueeze_742, unsqueeze_743, unsqueeze_744, unsqueeze_745, unsqueeze_746, unsqueeze_747, unsqueeze_748, unsqueeze_749
#   input_124 => add_215, add_216, mul_181, mul_182, rsqrt_83, sub_83, unsqueeze_734, unsqueeze_735, unsqueeze_736, unsqueeze_737, unsqueeze_738, unsqueeze_739, unsqueeze_740, unsqueeze_741
#   input_128 => add_222, add_223, mul_187, mul_188, rsqrt_86, sub_86, unsqueeze_758, unsqueeze_759, unsqueeze_760, unsqueeze_761, unsqueeze_762, unsqueeze_763, unsqueeze_764, unsqueeze_765
#   x2_23 => add_219
#   x_39 => add_224
# Graph fragment:
#   %convolution_60 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=convolution_60]
#   %arg414_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg414_1]
#   %arg415_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg415_1]
#   %arg416_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg416_1]
#   %arg417_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg417_1]
#   %add_214 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=add_214]
#   %arg418_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg418_1]
#   %arg419_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg419_1]
#   %arg420_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg420_1]
#   %arg421_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg421_1]
#   %add_219 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=add_219]
#   %convolution_62 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=convolution_62]
#   %arg428_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg428_1]
#   %arg429_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg429_1]
#   %arg430_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg430_1]
#   %arg431_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg431_1]
#   %unsqueeze_734 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg414_1, -1), kwargs = {})
#   %unsqueeze_735 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_734, -1), kwargs = {})
#   %sub_83 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_60, %unsqueeze_735), kwargs = {})
#   %add_215 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg415_1, 1e-05), kwargs = {})
#   %rsqrt_83 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_215,), kwargs = {})
#   %unsqueeze_736 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_83, -1), kwargs = {})
#   %unsqueeze_737 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_736, -1), kwargs = {})
#   %mul_181 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_83, %unsqueeze_737), kwargs = {})
#   %unsqueeze_738 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg416_1, -1), kwargs = {})
#   %unsqueeze_739 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_738, -1), kwargs = {})
#   %mul_182 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_181, %unsqueeze_739), kwargs = {})
#   %unsqueeze_740 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg417_1, -1), kwargs = {})
#   %unsqueeze_741 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_740, -1), kwargs = {})
#   %add_216 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_182, %unsqueeze_741), kwargs = {})
#   %unsqueeze_742 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg418_1, -1), kwargs = {})
#   %unsqueeze_743 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_742, -1), kwargs = {})
#   %sub_84 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_214, %unsqueeze_743), kwargs = {})
#   %add_217 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg419_1, 1e-05), kwargs = {})
#   %rsqrt_84 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_217,), kwargs = {})
#   %unsqueeze_744 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_84, -1), kwargs = {})
#   %unsqueeze_745 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_744, -1), kwargs = {})
#   %mul_183 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_84, %unsqueeze_745), kwargs = {})
#   %unsqueeze_746 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg420_1, -1), kwargs = {})
#   %unsqueeze_747 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_746, -1), kwargs = {})
#   %mul_184 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_183, %unsqueeze_747), kwargs = {})
#   %unsqueeze_748 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg421_1, -1), kwargs = {})
#   %unsqueeze_749 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_748, -1), kwargs = {})
#   %add_218 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_184, %unsqueeze_749), kwargs = {})
#   %add_219 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_216, %add_218), kwargs = {})
#   %unsqueeze_758 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg428_1, -1), kwargs = {})
#   %unsqueeze_759 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_758, -1), kwargs = {})
#   %sub_86 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_62, %unsqueeze_759), kwargs = {})
#   %add_222 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg429_1, 1e-05), kwargs = {})
#   %rsqrt_86 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_222,), kwargs = {})
#   %unsqueeze_760 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_86, -1), kwargs = {})
#   %unsqueeze_761 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_760, -1), kwargs = {})
#   %mul_187 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_86, %unsqueeze_761), kwargs = {})
#   %unsqueeze_762 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg430_1, -1), kwargs = {})
#   %unsqueeze_763 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_762, -1), kwargs = {})
#   %mul_188 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_187, %unsqueeze_763), kwargs = {})
#   %unsqueeze_764 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg431_1, -1), kwargs = {})
#   %unsqueeze_765 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_764, -1), kwargs = {})
#   %add_223 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_188, %unsqueeze_765), kwargs = {})
#   %add_224 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_219, %add_223), kwargs = {})
#   return %add_219,%add_224
triton_poi_fused__native_batch_norm_legit_no_training_add_65 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_65', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'in_ptr10': '*fp32', 'in_ptr11': '*fp32', 'in_ptr12': '*fp32', 'in_ptr13': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (13,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_65', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 15, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 82240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_65(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, in_ptr10, in_ptr11, in_ptr12, in_ptr13, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3920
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
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
    tmp25 = tl.load(in_ptr10 + (x0), xmask, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr11 + (x0), xmask, eviction_policy='evict_last')
    tmp31 = tl.load(in_ptr12 + (x0), xmask, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr13 + (x0), xmask, eviction_policy='evict_last')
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
    tmp26 = tmp24 - tmp25
    tmp28 = tmp27 + tmp4
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp26 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tmp35 = tmp23 + tmp34
    tl.store(in_out_ptr0 + (x2), tmp35, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o3/co3pwhpke6saibawsk27bo3n3zgnvd2n2hzu4cpc6ml7xdfozppq.py
# Topologically Sorted Source Nodes: [input_130, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_130 => add_225, add_226, mul_189, mul_190, rsqrt_87, sub_87, unsqueeze_766, unsqueeze_767, unsqueeze_768, unsqueeze_769, unsqueeze_770, unsqueeze_771, unsqueeze_772, unsqueeze_773
#   input_131 => relu_30
# Graph fragment:
#   %convolution_63 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=convolution_63]
#   %arg433_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg433_1]
#   %arg434_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg434_1]
#   %arg435_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg435_1]
#   %arg436_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg436_1]
#   %unsqueeze_766 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg433_1, -1), kwargs = {})
#   %unsqueeze_767 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_766, -1), kwargs = {})
#   %sub_87 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_63, %unsqueeze_767), kwargs = {})
#   %add_225 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg434_1, 1e-05), kwargs = {})
#   %rsqrt_87 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_225,), kwargs = {})
#   %unsqueeze_768 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_87, -1), kwargs = {})
#   %unsqueeze_769 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_768, -1), kwargs = {})
#   %mul_189 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_87, %unsqueeze_769), kwargs = {})
#   %unsqueeze_770 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg435_1, -1), kwargs = {})
#   %unsqueeze_771 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_770, -1), kwargs = {})
#   %mul_190 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_189, %unsqueeze_771), kwargs = {})
#   %unsqueeze_772 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg436_1, -1), kwargs = {})
#   %unsqueeze_773 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_772, -1), kwargs = {})
#   %add_226 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_190, %unsqueeze_773), kwargs = {})
#   %relu_30 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_226,), kwargs = {})
#   return %relu_30
triton_poi_fused__native_batch_norm_legit_no_training_relu_66 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_66', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_66', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 144960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_66(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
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
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5i/c5iaidspmos3r764oggznxsbmx4wj4lbejknzdmn522epy5mjsgg.py
# Topologically Sorted Source Nodes: [input_133, batch_norm_89, x2_24, x_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   batch_norm_89 => add_229, add_230, mul_193, mul_194, rsqrt_89, sub_89, unsqueeze_782, unsqueeze_783, unsqueeze_784, unsqueeze_785, unsqueeze_786, unsqueeze_787, unsqueeze_788, unsqueeze_789
#   input_133 => add_227, add_228, mul_191, mul_192, rsqrt_88, sub_88, unsqueeze_774, unsqueeze_775, unsqueeze_776, unsqueeze_777, unsqueeze_778, unsqueeze_779, unsqueeze_780, unsqueeze_781
#   x2_24 => add_231
#   x_40 => relu_31
# Graph fragment:
#   %convolution_64 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=convolution_64]
#   %arg438_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg438_1]
#   %arg439_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg439_1]
#   %arg440_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg440_1]
#   %arg441_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg441_1]
#   %relu_30 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=relu_30]
#   %arg442_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg442_1]
#   %arg443_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg443_1]
#   %arg444_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg444_1]
#   %arg445_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg445_1]
#   %add_231 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=add_231]
#   %unsqueeze_774 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg438_1, -1), kwargs = {})
#   %unsqueeze_775 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_774, -1), kwargs = {})
#   %sub_88 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_64, %unsqueeze_775), kwargs = {})
#   %add_227 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg439_1, 1e-05), kwargs = {})
#   %rsqrt_88 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_227,), kwargs = {})
#   %unsqueeze_776 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_88, -1), kwargs = {})
#   %unsqueeze_777 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_776, -1), kwargs = {})
#   %mul_191 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_88, %unsqueeze_777), kwargs = {})
#   %unsqueeze_778 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg440_1, -1), kwargs = {})
#   %unsqueeze_779 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_778, -1), kwargs = {})
#   %mul_192 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_191, %unsqueeze_779), kwargs = {})
#   %unsqueeze_780 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg441_1, -1), kwargs = {})
#   %unsqueeze_781 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_780, -1), kwargs = {})
#   %add_228 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_192, %unsqueeze_781), kwargs = {})
#   %unsqueeze_782 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg442_1, -1), kwargs = {})
#   %unsqueeze_783 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_782, -1), kwargs = {})
#   %sub_89 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_30, %unsqueeze_783), kwargs = {})
#   %add_229 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg443_1, 1e-05), kwargs = {})
#   %rsqrt_89 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_229,), kwargs = {})
#   %unsqueeze_784 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_89, -1), kwargs = {})
#   %unsqueeze_785 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_784, -1), kwargs = {})
#   %mul_193 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_89, %unsqueeze_785), kwargs = {})
#   %unsqueeze_786 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg444_1, -1), kwargs = {})
#   %unsqueeze_787 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_786, -1), kwargs = {})
#   %mul_194 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_193, %unsqueeze_787), kwargs = {})
#   %unsqueeze_788 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg445_1, -1), kwargs = {})
#   %unsqueeze_789 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_788, -1), kwargs = {})
#   %add_230 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_194, %unsqueeze_789), kwargs = {})
#   %add_231 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_228, %add_230), kwargs = {})
#   %relu_31 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_231,), kwargs = {})
#   return %add_231,%relu_31
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 195840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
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


# kernel path: /workspace/work/survey/cache/eu/ceup6fr7ugapqqddch7nvziajclwvrbxmijo4ojfkgkpakqttqab.py
# Topologically Sorted Source Nodes: [input_137, batch_norm_92, x2_25, x_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   batch_norm_92 => add_236, add_237, mul_199, mul_200, rsqrt_92, sub_92, unsqueeze_806, unsqueeze_807, unsqueeze_808, unsqueeze_809, unsqueeze_810, unsqueeze_811, unsqueeze_812, unsqueeze_813
#   input_137 => add_234, add_235, mul_197, mul_198, rsqrt_91, sub_91, unsqueeze_798, unsqueeze_799, unsqueeze_800, unsqueeze_801, unsqueeze_802, unsqueeze_803, unsqueeze_804, unsqueeze_805
#   x2_25 => add_238
#   x_41 => add_239
# Graph fragment:
#   %convolution_66 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=convolution_66]
#   %arg452_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg452_1]
#   %arg453_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg453_1]
#   %arg454_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg454_1]
#   %arg455_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg455_1]
#   %add_233 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=add_233]
#   %arg456_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg456_1]
#   %arg457_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg457_1]
#   %arg458_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg458_1]
#   %arg459_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg459_1]
#   %add_238 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=add_238]
#   %add_224 : Tensor "f32[1, 80, 7, 7][3920, 1, 560, 80]cuda:0" = PlaceHolder[target=add_224]
#   %unsqueeze_798 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg452_1, -1), kwargs = {})
#   %unsqueeze_799 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_798, -1), kwargs = {})
#   %sub_91 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_66, %unsqueeze_799), kwargs = {})
#   %add_234 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg453_1, 1e-05), kwargs = {})
#   %rsqrt_91 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_234,), kwargs = {})
#   %unsqueeze_800 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_91, -1), kwargs = {})
#   %unsqueeze_801 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_800, -1), kwargs = {})
#   %mul_197 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_91, %unsqueeze_801), kwargs = {})
#   %unsqueeze_802 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg454_1, -1), kwargs = {})
#   %unsqueeze_803 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_802, -1), kwargs = {})
#   %mul_198 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_197, %unsqueeze_803), kwargs = {})
#   %unsqueeze_804 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg455_1, -1), kwargs = {})
#   %unsqueeze_805 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_804, -1), kwargs = {})
#   %add_235 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_198, %unsqueeze_805), kwargs = {})
#   %unsqueeze_806 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg456_1, -1), kwargs = {})
#   %unsqueeze_807 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_806, -1), kwargs = {})
#   %sub_92 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_233, %unsqueeze_807), kwargs = {})
#   %add_236 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg457_1, 1e-05), kwargs = {})
#   %rsqrt_92 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_236,), kwargs = {})
#   %unsqueeze_808 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_92, -1), kwargs = {})
#   %unsqueeze_809 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_808, -1), kwargs = {})
#   %mul_199 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_92, %unsqueeze_809), kwargs = {})
#   %unsqueeze_810 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg458_1, -1), kwargs = {})
#   %unsqueeze_811 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_810, -1), kwargs = {})
#   %mul_200 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_199, %unsqueeze_811), kwargs = {})
#   %unsqueeze_812 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg459_1, -1), kwargs = {})
#   %unsqueeze_813 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_812, -1), kwargs = {})
#   %add_237 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_200, %unsqueeze_813), kwargs = {})
#   %add_238 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_235, %add_237), kwargs = {})
#   %add_239 : Tensor "f32[1, 80, 7, 7][3920, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_238, %add_224), kwargs = {})
#   return %add_238,%add_239
triton_poi_fused__native_batch_norm_legit_no_training_add_68 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_68', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'in_ptr9': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_68', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 11, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 80960}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_68(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, in_ptr9, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3920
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
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp24 = tl.load(in_ptr9 + (x2), xmask)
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
    tmp25 = tmp23 + tmp24
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ke/ckeakdyisqgdslod7icjruvoyu4o4lvdep2cz34zdlgupoaqvzhg.py
# Topologically Sorted Source Nodes: [input_142, batch_norm_95, x2_26, x_42, x_se_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   batch_norm_95 => add_244, add_245, mul_205, mul_206, rsqrt_95, sub_95, unsqueeze_830, unsqueeze_831, unsqueeze_832, unsqueeze_833, unsqueeze_834, unsqueeze_835, unsqueeze_836, unsqueeze_837
#   input_142 => add_242, add_243, mul_203, mul_204, rsqrt_94, sub_94, unsqueeze_822, unsqueeze_823, unsqueeze_824, unsqueeze_825, unsqueeze_826, unsqueeze_827, unsqueeze_828, unsqueeze_829
#   x2_26 => add_246
#   x_42 => relu_33
#   x_se_20 => mean_5
# Graph fragment:
#   %convolution_68 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=convolution_68]
#   %arg466_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg466_1]
#   %arg467_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg467_1]
#   %arg468_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg468_1]
#   %arg469_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg469_1]
#   %relu_32 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=relu_32]
#   %arg470_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg470_1]
#   %arg471_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg471_1]
#   %arg472_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg472_1]
#   %arg473_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg473_1]
#   %add_246 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=add_246]
#   %unsqueeze_822 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg466_1, -1), kwargs = {})
#   %unsqueeze_823 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_822, -1), kwargs = {})
#   %sub_94 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_68, %unsqueeze_823), kwargs = {})
#   %add_242 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg467_1, 1e-05), kwargs = {})
#   %rsqrt_94 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_242,), kwargs = {})
#   %unsqueeze_824 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_94, -1), kwargs = {})
#   %unsqueeze_825 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_824, -1), kwargs = {})
#   %mul_203 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_94, %unsqueeze_825), kwargs = {})
#   %unsqueeze_826 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg468_1, -1), kwargs = {})
#   %unsqueeze_827 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_826, -1), kwargs = {})
#   %mul_204 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_203, %unsqueeze_827), kwargs = {})
#   %unsqueeze_828 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg469_1, -1), kwargs = {})
#   %unsqueeze_829 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_828, -1), kwargs = {})
#   %add_243 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_204, %unsqueeze_829), kwargs = {})
#   %unsqueeze_830 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg470_1, -1), kwargs = {})
#   %unsqueeze_831 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_830, -1), kwargs = {})
#   %sub_95 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%relu_32, %unsqueeze_831), kwargs = {})
#   %add_244 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg471_1, 1e-05), kwargs = {})
#   %rsqrt_95 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_244,), kwargs = {})
#   %unsqueeze_832 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_95, -1), kwargs = {})
#   %unsqueeze_833 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_832, -1), kwargs = {})
#   %mul_205 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_95, %unsqueeze_833), kwargs = {})
#   %unsqueeze_834 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg472_1, -1), kwargs = {})
#   %unsqueeze_835 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_834, -1), kwargs = {})
#   %mul_206 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_205, %unsqueeze_835), kwargs = {})
#   %unsqueeze_836 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg473_1, -1), kwargs = {})
#   %unsqueeze_837 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_836, -1), kwargs = {})
#   %add_245 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_206, %unsqueeze_837), kwargs = {})
#   %add_246 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_243, %add_245), kwargs = {})
#   %relu_33 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_246,), kwargs = {})
#   %mean_5 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_33, [2, 3], True), kwargs = {})
#   return %add_246,%buf182
triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 10, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 197760, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp8 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0 + 240*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp13 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp15 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr8 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 1e-05, tl.float32)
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
    tmp24 = tl.full([1, 1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tmp26 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp28 = tl.where(r0_mask & xmask, tmp26, 0)
    tmp29 = tl.sum(tmp28, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (x0 + 240*r0_1), tmp23, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp29, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rq/crqjngvquqfnnaqkzt5p6kqejhivul3xiuszml5obmhc7jyk5rgb.py
# Topologically Sorted Source Nodes: [x_42, x_se_20, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_21 => view_31
#   getitem_20 => unsqueeze_838
#   mul_15 => mul_207
#   v_10 => view_30
#   x_42 => relu_33
#   x_se_20 => mean_5
#   y_20 => sum_11
# Graph fragment:
#   %buf182 : Tensor "f32[1, 240, 1, 1][240, 1, 240, 240]cuda:0" = PlaceHolder[target=buf182]
#   %arg474_1 : Tensor "f32[60, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=arg474_1]
#   %relu_33 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_246,), kwargs = {})
#   %mean_5 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_33, [2, 3], True), kwargs = {})
#   %view_30 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_5, [1, 240]), kwargs = {})
#   %unsqueeze_838 : Tensor "f32[1, 1, 240][240, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_30, 1), kwargs = {})
#   %view_31 : Tensor "f32[60, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg474_1, [60, 240]), kwargs = {})
#   %mul_207 : Tensor "f32[1, 60, 240][14400, 240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_838, %view_31), kwargs = {})
#   %sum_11 : Tensor "f32[1, 60][60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_207, [-1]), kwargs = {})
#   return %sum_11
triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70 = async_compile.triton('triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 480, 'r0_': 58560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 60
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
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rl/crlrc63byhrwxkvrnor5ugq4sr7ln76svumfo2ddzuftzflureva.py
# Topologically Sorted Source Nodes: [y_21, x_se_21, x_se_22, mul_16, flatten_23, y_22], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   flatten_23 => view_34
#   mul_16 => mul_208, unsqueeze_847, unsqueeze_848, unsqueeze_849, view_35
#   x_se_21 => unsqueeze_839, unsqueeze_840
#   x_se_22 => relu_34, squeeze_10, squeeze_11
#   y_21 => add_247
#   y_22 => sum_12
# Graph fragment:
#   %sum_11 : Tensor "f32[1, 60][60, 1]cuda:0" = PlaceHolder[target=sum_11]
#   %arg475_1 : Tensor "f32[60][1]cuda:0" = PlaceHolder[target=arg475_1]
#   %arg476_1 : Tensor "f32[240, 60, 1, 1][60, 1, 1, 1]cuda:0" = PlaceHolder[target=arg476_1]
#   %add_247 : Tensor "f32[1, 60][60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_11, %arg475_1), kwargs = {})
#   %unsqueeze_839 : Tensor "f32[1, 60, 1][60, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_247, 2), kwargs = {})
#   %unsqueeze_840 : Tensor "f32[1, 60, 1, 1][60, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_839, 3), kwargs = {})
#   %relu_34 : Tensor "f32[1, 60, 1, 1][60, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_840,), kwargs = {})
#   %squeeze_10 : Tensor "f32[1, 60, 1][60, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%relu_34, 3), kwargs = {})
#   %squeeze_11 : Tensor "f32[1, 60][60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.squeeze.dim](args = (%squeeze_10, 2), kwargs = {})
#   %unsqueeze_847 : Tensor "f32[1, 60, 1][60, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%squeeze_11, 2), kwargs = {})
#   %unsqueeze_848 : Tensor "f32[1, 60, 1, 1][60, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_847, 3), kwargs = {})
#   %view_35 : Tensor "f32[1, 60][60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%unsqueeze_848, [1, 60]), kwargs = {})
#   %unsqueeze_849 : Tensor "f32[1, 1, 60][60, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_35, 1), kwargs = {})
#   %view_34 : Tensor "f32[240, 60][60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg476_1, [240, 60]), kwargs = {})
#   %mul_208 : Tensor "f32[1, 240, 60][14400, 60, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_849, %view_34), kwargs = {})
#   %sum_12 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_208, [-1]), kwargs = {})
#   return %sum_12
triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71 = async_compile.triton('triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1920, 'r0_': 58080}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 240
    r0_numel = 60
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
    tmp5 = tl.load(in_ptr2 + (r0_1 + 60*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/eg/cegu4syhwobdjyi6p7mcdvntzja2nxl65fptklzl7mhy5huojfau.py
# Topologically Sorted Source Nodes: [x_42, y_23, x_se_23, hardsigmoid_5, x_43], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
# Source node to ATen node mapping:
#   hardsigmoid_5 => add_249, clamp_max_5, clamp_min_5, div_5
#   x_42 => relu_33
#   x_43 => mul_209
#   x_se_23 => unsqueeze_850, unsqueeze_851
#   y_23 => add_248
# Graph fragment:
#   %add_246 : Tensor "f32[1, 240, 7, 7][11760, 1, 1680, 240]cuda:0" = PlaceHolder[target=add_246]
#   %sum_12 : Tensor "f32[1, 240][240, 1]cuda:0" = PlaceHolder[target=sum_12]
#   %arg477_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg477_1]
#   %relu_33 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_246,), kwargs = {})
#   %add_248 : Tensor "f32[1, 240][240, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_12, %arg477_1), kwargs = {})
#   %unsqueeze_850 : Tensor "f32[1, 240, 1][240, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_248, 2), kwargs = {})
#   %unsqueeze_851 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_850, 3), kwargs = {})
#   %add_249 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%unsqueeze_851, 3), kwargs = {})
#   %clamp_min_5 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%add_249, 0), kwargs = {})
#   %clamp_max_5 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_max.default](args = (%clamp_min_5, 6), kwargs = {})
#   %div_5 : Tensor "f32[1, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%clamp_max_5, 6), kwargs = {})
#   %mul_209 : Tensor "f32[1, 240, 7, 7][11760, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_33, %div_5), kwargs = {})
#   return %mul_209
triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72 = async_compile.triton('triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 143040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 11760
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 240)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp3 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.full([1], 0, tl.int32)
    tmp2 = tl.maximum(tmp1, tmp0, tl.PropagateNan.ALL)
    tmp5 = tmp3 + tmp4
    tmp6 = tl.full([1], 3.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tl.full([1], 0.0, tl.float32)
    tmp9 = tl.maximum(tmp7, tmp8, tl.PropagateNan.ALL)
    tmp10 = tl.full([1], 6.0, tl.float32)
    tmp11 = tl.minimum(tmp9, tmp10, tl.PropagateNan.ALL)
    tmp12 = tl.full([1], 0.16666666666666666, tl.float32)
    tmp13 = tmp11 * tmp12
    tmp14 = tmp2 * tmp13
    tl.store(in_out_ptr0 + (x2), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lo/cloc4sqk5rgffp3n43muyswnf5eudxe2mmdgk3566zpkvc75fnf4.py
# Topologically Sorted Source Nodes: [x_51, x_52, x_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   x_51 => add_291, add_292, mul_243, mul_244, rsqrt_111, sub_111, unsqueeze_986, unsqueeze_987, unsqueeze_988, unsqueeze_989, unsqueeze_990, unsqueeze_991, unsqueeze_992, unsqueeze_993
#   x_52 => relu_40
#   x_53 => mean_7
# Graph fragment:
#   %convolution_79 : Tensor "f32[1, 480, 7, 7][23520, 1, 3360, 480]cuda:0" = PlaceHolder[target=convolution_79]
#   %arg553_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg553_1]
#   %arg554_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg554_1]
#   %arg555_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg555_1]
#   %arg556_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg556_1]
#   %unsqueeze_986 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg553_1, -1), kwargs = {})
#   %unsqueeze_987 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_986, -1), kwargs = {})
#   %sub_111 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_79, %unsqueeze_987), kwargs = {})
#   %add_291 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg554_1, 1e-05), kwargs = {})
#   %rsqrt_111 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_291,), kwargs = {})
#   %unsqueeze_988 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_111, -1), kwargs = {})
#   %unsqueeze_989 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_988, -1), kwargs = {})
#   %mul_243 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_111, %unsqueeze_989), kwargs = {})
#   %unsqueeze_990 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg555_1, -1), kwargs = {})
#   %unsqueeze_991 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_990, -1), kwargs = {})
#   %mul_244 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_243, %unsqueeze_991), kwargs = {})
#   %unsqueeze_992 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg556_1, -1), kwargs = {})
#   %unsqueeze_993 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_992, -1), kwargs = {})
#   %add_292 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_244, %unsqueeze_993), kwargs = {})
#   %relu_40 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_292,), kwargs = {})
#   %mean_7 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_40, [-1, -2], True), kwargs = {})
#   return %buf215
triton_per_fused__native_batch_norm_legit_no_training_mean_relu_73 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_relu_73', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_relu_73', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 105600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_relu_73(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 480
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
    tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr0 + (x0), tmp17, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/go/cgopu5ecuzd7zuhy4t5cptwco7zsx67rhechryxpvq3uxoz5trat.py
# Topologically Sorted Source Nodes: [x_51, x_52, x_53, v_14, getitem_28, flatten_29, mul_21, y_28, y_29, x_54, x_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
# Source node to ATen node mapping:
#   flatten_29 => view_43
#   getitem_28 => unsqueeze_994
#   mul_21 => mul_245
#   v_14 => view_42
#   x_51 => add_291, add_292, mul_243, mul_244, rsqrt_111, sub_111, unsqueeze_986, unsqueeze_987, unsqueeze_988, unsqueeze_989, unsqueeze_990, unsqueeze_991, unsqueeze_992, unsqueeze_993
#   x_52 => relu_40
#   x_53 => mean_7
#   x_54 => unsqueeze_995, unsqueeze_996
#   x_55 => relu_41
#   y_28 => sum_15
#   y_29 => add_293
# Graph fragment:
#   %buf215 : Tensor "f32[1, 480, 1, 1][480, 1, 480, 480]cuda:0" = PlaceHolder[target=buf215]
#   %arg557_1 : Tensor "f32[1280, 480, 1, 1][480, 1, 1, 1]cuda:0" = PlaceHolder[target=arg557_1]
#   %sum_15 : Tensor "f32[1, 1280][1280, 1]cuda:0" = PlaceHolder[target=sum_15]
#   %arg558_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg558_1]
#   %unsqueeze_986 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg553_1, -1), kwargs = {})
#   %unsqueeze_987 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_986, -1), kwargs = {})
#   %sub_111 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_79, %unsqueeze_987), kwargs = {})
#   %add_291 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg554_1, 1e-05), kwargs = {})
#   %rsqrt_111 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_291,), kwargs = {})
#   %unsqueeze_988 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_111, -1), kwargs = {})
#   %unsqueeze_989 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_988, -1), kwargs = {})
#   %mul_243 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_111, %unsqueeze_989), kwargs = {})
#   %unsqueeze_990 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg555_1, -1), kwargs = {})
#   %unsqueeze_991 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_990, -1), kwargs = {})
#   %mul_244 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_243, %unsqueeze_991), kwargs = {})
#   %unsqueeze_992 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg556_1, -1), kwargs = {})
#   %unsqueeze_993 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_992, -1), kwargs = {})
#   %add_292 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_244, %unsqueeze_993), kwargs = {})
#   %relu_40 : Tensor "f32[1, 480, 7, 7][23520, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_292,), kwargs = {})
#   %mean_7 : Tensor "f32[1, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_40, [-1, -2], True), kwargs = {})
#   %view_42 : Tensor "f32[1, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mean_7, [1, 480]), kwargs = {})
#   %unsqueeze_994 : Tensor "f32[1, 1, 480][480, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_42, 1), kwargs = {})
#   %view_43 : Tensor "f32[1280, 480][480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%arg557_1, [1280, 480]), kwargs = {})
#   %mul_245 : Tensor "f32[1, 1280, 480][614400, 480, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%unsqueeze_994, %view_43), kwargs = {})
#   %sum_15 : Tensor "f32[1, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_245, [-1]), kwargs = {})
#   %add_293 : Tensor "f32[1, 1280][1280, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%sum_15, %arg558_1), kwargs = {})
#   %unsqueeze_995 : Tensor "f32[1, 1280, 1][1280, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_293, 2), kwargs = {})
#   %unsqueeze_996 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_995, 3), kwargs = {})
#   %relu_41 : Tensor "f32[1, 1280, 1, 1][1280, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%unsqueeze_996,), kwargs = {})
#   return %sum_15,%relu_41
triton_per_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sum_unsqueeze_view_74 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sum_unsqueeze_view_74', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sum_unsqueeze_view_74', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 15360, 'r0_': 2459520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sum_unsqueeze_view_74(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1280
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
    tmp9 = tl.load(in_ptr2 + (x0), xmask)
    tmp1 = tl.full([1, 1], 49.0, tl.float32)
    tmp2 = (tmp0 / tmp1)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp10 = tmp8 + tmp9
    tmp11 = tl.full([1, 1], 0, tl.int32)
    tmp12 = tl.maximum(tmp11, tmp10, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp12, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1, arg534_1, arg535_1, arg536_1, arg537_1, arg538_1, arg539_1, arg540_1, arg541_1, arg542_1, arg543_1, arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1, arg552_1, arg553_1, arg554_1, arg555_1, arg556_1, arg557_1, arg558_1, arg559_1, arg560_1 = args
        args.clear()
        assert_size_stride(arg1_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg1_1, buf0, 3, 50176, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg0_1, (8, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((8, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 24, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 8, 112, 112), (100352, 1, 896, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((8, ), (8, ), (8, ), (8, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            # Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_2.run(buf3, arg2_1, arg3_1, arg4_1, arg5_1, 100352, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (4, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf4 = extern_kernels.convolution(buf3, arg6_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf4, (1, 4, 112, 112), (50176, 1, 448, 4), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((4, ), (4, ), (4, ), (4, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf5 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_3.run(buf5, arg7_1, arg8_1, arg9_1, arg10_1, 50176, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            assert_size_stride(arg11_1, (4, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf6 = extern_kernels.convolution(buf5, arg11_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=4, bias=None)
            assert_tensor_metadata(buf6, (1, 4, 112, 112), (50176, 1, 448, 4), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1), ((4, ), (4, ), (4, ), (4, ), (4, ), (4, ), (4, ), (4, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf7 = buf6; del buf6  # reuse
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [input_5, batch_norm_3, x2, x_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4.run(buf8, arg12_1, arg13_1, arg14_1, arg15_1, buf5, arg16_1, arg17_1, arg18_1, arg19_1, 50176, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            del arg16_1
            del arg17_1
            del arg18_1
            del arg19_1
            del buf5
            assert_size_stride(arg20_1, (8, 4, 1, 1), (4, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_3, input_6], Original ATen: [aten.relu, aten.convolution]
            buf9 = extern_kernels.convolution(buf8, arg20_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf9, (1, 8, 112, 112), (100352, 1, 896, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg20_1
            del buf8
            assert_size_stride_grouped((arg21_1, arg22_1, arg23_1, arg24_1), ((8, ), (8, ), (8, ), (8, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf10 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [input_7], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_5.run(buf10, arg21_1, arg22_1, arg23_1, arg24_1, 100352, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            assert_size_stride(arg25_1, (8, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_8], Original ATen: [aten.convolution]
            buf11 = extern_kernels.convolution(buf10, arg25_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=8, bias=None)
            assert_tensor_metadata(buf11, (1, 8, 112, 112), (100352, 1, 896, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            assert_size_stride_grouped((arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1), ((8, ), (8, ), (8, ), (8, ), (8, ), (8, ), (8, ), (8, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf12 = buf11; del buf11  # reuse
            buf13 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_9, batch_norm_6, x2_1, x_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_6.run(buf13, arg26_1, arg27_1, arg28_1, arg29_1, buf10, arg30_1, arg31_1, arg32_1, arg33_1, buf3, 100352, stream=raw_stream0)
            del arg26_1
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            del arg31_1
            del arg32_1
            del arg33_1
            del buf10
            del buf3
            assert_size_stride(arg34_1, (12, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_10], Original ATen: [aten.convolution]
            buf14 = extern_kernels.convolution(buf13, arg34_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 12, 112, 112), (150528, 1, 1344, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg34_1
            assert_size_stride(arg67_1, (8, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_19], Original ATen: [aten.convolution]
            buf25 = extern_kernels.convolution(buf13, arg67_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=8, bias=None)
            assert_tensor_metadata(buf25, (1, 8, 56, 56), (25088, 1, 448, 8), torch.float32, 'torch.ops.aten.convolution.default')
            del arg67_1
            del buf13
            assert_size_stride_grouped((arg35_1, arg36_1, arg37_1, arg38_1), ((12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_7.run(buf15, arg35_1, arg36_1, arg37_1, arg38_1, 150528, stream=raw_stream0)
            del arg35_1
            del arg36_1
            del arg37_1
            del arg38_1
            assert_size_stride_grouped((arg68_1, arg69_1, arg70_1, arg71_1), ((8, ), (8, ), (8, ), (8, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf26 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [input_20], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_8.run(buf26, arg68_1, arg69_1, arg70_1, arg71_1, 25088, stream=raw_stream0)
            del arg68_1
            del arg69_1
            del arg70_1
            del arg71_1
            assert_size_stride(arg39_1, (12, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_13], Original ATen: [aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg39_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=12, bias=None)
            assert_tensor_metadata(buf16, (1, 12, 112, 112), (150528, 1, 1344, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg39_1
            assert_size_stride_grouped((arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1), ((12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [input_14, batch_norm_9, x2_2, x_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9.run(buf18, arg40_1, arg41_1, arg42_1, arg43_1, buf15, arg44_1, arg45_1, arg46_1, arg47_1, 150528, stream=raw_stream0)
            del arg40_1
            del arg41_1
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            del arg46_1
            del arg47_1
            del buf15
            assert_size_stride(arg72_1, (12, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf27 = extern_kernels.convolution(buf26, arg72_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg72_1
            del buf26
            assert_size_stride(arg48_1, (12, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_5, x_6], Original ATen: [aten.relu, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg48_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=12, bias=None)
            assert_tensor_metadata(buf19, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg48_1
            del buf18
            assert_size_stride_grouped((arg49_1, arg50_1, arg51_1, arg52_1), ((12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [x_7], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf20, arg49_1, arg50_1, arg51_1, arg52_1, 37632, stream=raw_stream0)
            del arg49_1
            del arg50_1
            del arg51_1
            del arg52_1
            assert_size_stride(arg53_1, (12, 12, 1, 1), (12, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_7, input_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg53_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg53_1
            del buf20
            assert_size_stride_grouped((arg54_1, arg55_1, arg56_1, arg57_1), ((12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_16], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf22, arg54_1, arg55_1, arg56_1, arg57_1, 37632, stream=raw_stream0)
            del arg54_1
            del arg55_1
            del arg56_1
            del arg57_1
            assert_size_stride(arg58_1, (12, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_17], Original ATen: [aten.convolution]
            buf23 = extern_kernels.convolution(buf22, arg58_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=12, bias=None)
            assert_tensor_metadata(buf23, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg58_1
            assert_size_stride_grouped((arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg73_1, arg74_1, arg75_1, arg76_1), ((12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = buf23; del buf23  # reuse
            buf28 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_18, batch_norm_13, x2_3, input_22, x_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_11.run(buf28, arg59_1, arg60_1, arg61_1, arg62_1, buf22, arg63_1, arg64_1, arg65_1, arg66_1, buf27, arg73_1, arg74_1, arg75_1, arg76_1, 37632, stream=raw_stream0)
            del arg59_1
            del arg60_1
            del arg61_1
            del arg62_1
            del arg63_1
            del arg64_1
            del arg65_1
            del arg66_1
            del arg73_1
            del arg74_1
            del arg75_1
            del arg76_1
            del buf22
            del buf27
            assert_size_stride(arg77_1, (20, 12, 1, 1), (12, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_23], Original ATen: [aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg77_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 20, 56, 56), (62720, 1, 1120, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1, arg81_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [input_24, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf30, arg78_1, arg79_1, arg80_1, arg81_1, 62720, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            del arg81_1
            assert_size_stride(arg82_1, (20, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_26], Original ATen: [aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg82_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf31, (1, 20, 56, 56), (62720, 1, 1120, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            assert_size_stride_grouped((arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1), ((20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf32 = buf31; del buf31  # reuse
            buf33 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [input_27, batch_norm_18, x2_4, x_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13.run(buf33, arg83_1, arg84_1, arg85_1, arg86_1, buf30, arg87_1, arg88_1, arg89_1, arg90_1, 62720, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del arg85_1
            del arg86_1
            del arg87_1
            del arg88_1
            del arg89_1
            del arg90_1
            del buf30
            assert_size_stride(arg91_1, (12, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_9, input_28], Original ATen: [aten.relu, aten.convolution]
            buf34 = extern_kernels.convolution(buf33, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf34, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf33
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf35 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [input_29], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf35, arg92_1, arg93_1, arg94_1, arg95_1, 37632, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            assert_size_stride(arg96_1, (12, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30], Original ATen: [aten.convolution]
            buf36 = extern_kernels.convolution(buf35, arg96_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=12, bias=None)
            assert_tensor_metadata(buf36, (1, 12, 56, 56), (37632, 1, 672, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            assert_size_stride_grouped((arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1), ((12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf37 = buf36; del buf36  # reuse
            buf38 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [input_31, batch_norm_21, x2_5, x_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_14.run(buf38, arg97_1, arg98_1, arg99_1, arg100_1, buf35, arg101_1, arg102_1, arg103_1, arg104_1, buf28, 37632, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg102_1
            del arg103_1
            del arg104_1
            del arg97_1
            del arg98_1
            del arg99_1
            del buf28
            del buf35
            assert_size_stride(arg105_1, (20, 12, 1, 1), (12, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_32], Original ATen: [aten.convolution]
            buf39 = extern_kernels.convolution(buf38, arg105_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf39, (1, 20, 56, 56), (62720, 1, 1120, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg105_1
            assert_size_stride(arg142_1, (12, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_41], Original ATen: [aten.convolution]
            buf55 = extern_kernels.convolution(buf38, arg142_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=12, bias=None)
            assert_tensor_metadata(buf55, (1, 12, 28, 28), (9408, 1, 336, 12), torch.float32, 'torch.ops.aten.convolution.default')
            del arg142_1
            del buf38
            assert_size_stride_grouped((arg106_1, arg107_1, arg108_1, arg109_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf40 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [input_33, input_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf40, arg106_1, arg107_1, arg108_1, arg109_1, 62720, stream=raw_stream0)
            del arg106_1
            del arg107_1
            del arg108_1
            del arg109_1
            assert_size_stride_grouped((arg143_1, arg144_1, arg145_1, arg146_1), ((12, ), (12, ), (12, ), (12, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf56 = buf55; del buf55  # reuse
            # Topologically Sorted Source Nodes: [input_42], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_15.run(buf56, arg143_1, arg144_1, arg145_1, arg146_1, 9408, stream=raw_stream0)
            del arg143_1
            del arg144_1
            del arg145_1
            del arg146_1
            assert_size_stride(arg110_1, (20, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten.convolution]
            buf41 = extern_kernels.convolution(buf40, arg110_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf41, (1, 20, 56, 56), (62720, 1, 1120, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg110_1
            assert_size_stride_grouped((arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1), ((20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf42 = buf41; del buf41  # reuse
            buf43 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [input_36, batch_norm_24, x2_6, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13.run(buf43, arg111_1, arg112_1, arg113_1, arg114_1, buf40, arg115_1, arg116_1, arg117_1, arg118_1, 62720, stream=raw_stream0)
            del arg111_1
            del arg112_1
            del arg113_1
            del arg114_1
            del arg115_1
            del arg116_1
            del arg117_1
            del arg118_1
            del buf40
            assert_size_stride(arg147_1, (20, 12, 1, 1), (12, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf57 = extern_kernels.convolution(buf56, arg147_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf57, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg147_1
            del buf56
            assert_size_stride(arg119_1, (20, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [x_11, x_12], Original ATen: [aten.relu, aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg119_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf44, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg119_1
            del buf43
            assert_size_stride_grouped((arg120_1, arg121_1, arg122_1, arg123_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [x_13], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_16.run(buf45, arg120_1, arg121_1, arg122_1, arg123_1, 15680, stream=raw_stream0)
            del arg120_1
            del arg121_1
            del arg122_1
            del arg123_1
            buf46 = empty_strided_cuda((1, 20, 1, 1, 7), (140, 1, 140, 140, 20), torch.float32)
            # Topologically Sorted Source Nodes: [x_se], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_17.run(buf45, buf46, 140, 112, stream=raw_stream0)
            buf47 = empty_strided_cuda((1, 20, 1, 1), (20, 1, 20, 20), torch.float32)
            # Topologically Sorted Source Nodes: [x_se], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_18.run(buf46, buf47, 20, 7, stream=raw_stream0)
            del buf46
            assert_size_stride(arg124_1, (8, 20, 1, 1), (20, 1, 1, 1), 'input')
            buf48 = empty_strided_cuda((1, 8), (8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_se, v, getitem, flatten_1, mul, y], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_19.run(buf47, arg124_1, buf48, 8, 20, stream=raw_stream0)
            del arg124_1
            assert_size_stride_grouped((arg125_1, arg126_1), ((8, ), (20, 8, 1, 1)), ((1, ), (8, 1, 1, 1)), 'input')
            buf49 = reinterpret_tensor(buf47, (1, 20), (20, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [y_1, x_se_1, x_se_2, mul_1, flatten_3, y_2], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_20.run(buf48, arg125_1, arg126_1, buf49, 20, 8, stream=raw_stream0)
            del arg125_1
            del arg126_1
            assert_size_stride(arg127_1, (20, ), (1, ), 'input')
            buf50 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [y_3, x_se_3, hardsigmoid, x_14], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_unsqueeze_21.run(buf50, buf49, arg127_1, 15680, stream=raw_stream0)
            del arg127_1
            del buf49
            assert_size_stride(arg128_1, (20, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_3, x_se_3, hardsigmoid, x_14, input_37], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf51 = extern_kernels.convolution(buf50, arg128_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf51, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg128_1
            del buf50
            assert_size_stride_grouped((arg129_1, arg130_1, arg131_1, arg132_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf52 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_16.run(buf52, arg129_1, arg130_1, arg131_1, arg132_1, 15680, stream=raw_stream0)
            del arg129_1
            del arg130_1
            del arg131_1
            del arg132_1
            assert_size_stride(arg133_1, (20, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39], Original ATen: [aten.convolution]
            buf53 = extern_kernels.convolution(buf52, arg133_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf53, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg133_1
            assert_size_stride_grouped((arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg148_1, arg149_1, arg150_1, arg151_1), ((20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf54 = buf53; del buf53  # reuse
            buf58 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_40, batch_norm_28, x2_7, input_44, x_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_22.run(buf58, arg134_1, arg135_1, arg136_1, arg137_1, buf52, arg138_1, arg139_1, arg140_1, arg141_1, buf57, arg148_1, arg149_1, arg150_1, arg151_1, 15680, stream=raw_stream0)
            del arg134_1
            del arg135_1
            del arg136_1
            del arg137_1
            del arg138_1
            del arg139_1
            del arg140_1
            del arg141_1
            del arg148_1
            del arg149_1
            del arg150_1
            del arg151_1
            del buf52
            del buf57
            assert_size_stride(arg152_1, (32, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45], Original ATen: [aten.convolution]
            buf59 = extern_kernels.convolution(buf58, arg152_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf59, (1, 32, 28, 28), (25088, 1, 896, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg152_1
            assert_size_stride_grouped((arg153_1, arg154_1, arg155_1, arg156_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf60 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [input_46, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_23.run(buf60, arg153_1, arg154_1, arg155_1, arg156_1, 25088, stream=raw_stream0)
            del arg153_1
            del arg154_1
            del arg155_1
            del arg156_1
            assert_size_stride(arg157_1, (32, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48], Original ATen: [aten.convolution]
            buf61 = extern_kernels.convolution(buf60, arg157_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=32, bias=None)
            assert_tensor_metadata(buf61, (1, 32, 28, 28), (25088, 1, 896, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg157_1
            assert_size_stride_grouped((arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1), ((32, ), (32, ), (32, ), (32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_49, batch_norm_33, x2_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_24.run(buf62, arg158_1, arg159_1, arg160_1, arg161_1, buf60, arg162_1, arg163_1, arg164_1, arg165_1, 25088, stream=raw_stream0)
            del arg158_1
            del arg159_1
            del arg160_1
            del arg161_1
            del arg162_1
            del arg163_1
            del arg164_1
            del arg165_1
            del buf60
            buf63 = empty_strided_cuda((1, 32, 1, 1, 7), (224, 1, 224, 224, 32), torch.float32)
            # Topologically Sorted Source Nodes: [x_16, x_se_4], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_relu_25.run(buf62, buf63, 224, 112, stream=raw_stream0)
            buf64 = empty_strided_cuda((1, 32, 1, 1), (32, 1, 32, 32), torch.float32)
            # Topologically Sorted Source Nodes: [x_16, x_se_4], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_relu_26.run(buf63, buf64, 32, 7, stream=raw_stream0)
            del buf63
            assert_size_stride(arg166_1, (8, 32, 1, 1), (32, 1, 1, 1), 'input')
            buf65 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [x_16, x_se_4, v_2, getitem_4, flatten_5, mul_3, y_4], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_relu_sum_unsqueeze_view_27.run(buf64, arg166_1, buf65, 8, 32, stream=raw_stream0)
            del arg166_1
            assert_size_stride_grouped((arg167_1, arg168_1), ((8, ), (32, 8, 1, 1)), ((1, ), (8, 1, 1, 1)), 'input')
            buf66 = reinterpret_tensor(buf64, (1, 32), (32, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [y_5, x_se_5, x_se_6, mul_4, flatten_7, y_6], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_28.run(buf65, arg167_1, arg168_1, buf66, 32, 8, stream=raw_stream0)
            del arg167_1
            del arg168_1
            del buf65
            assert_size_stride(arg169_1, (32, ), (1, ), 'input')
            buf67 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [x_16, y_7, x_se_7, hardsigmoid_1, x_17], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_29.run(buf67, buf66, arg169_1, 25088, stream=raw_stream0)
            del arg169_1
            assert_size_stride(arg170_1, (20, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_16, y_7, x_se_7, hardsigmoid_1, x_17, input_50], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf68 = extern_kernels.convolution(buf67, arg170_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf68, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg170_1
            del buf67
            assert_size_stride_grouped((arg171_1, arg172_1, arg173_1, arg174_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf69 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_51], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_16.run(buf69, arg171_1, arg172_1, arg173_1, arg174_1, 15680, stream=raw_stream0)
            del arg171_1
            del arg172_1
            del arg173_1
            del arg174_1
            assert_size_stride(arg175_1, (20, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_52], Original ATen: [aten.convolution]
            buf70 = extern_kernels.convolution(buf69, arg175_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf70, (1, 20, 28, 28), (15680, 1, 560, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg175_1
            assert_size_stride_grouped((arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1), ((20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf70; del buf70  # reuse
            buf72 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [input_53, batch_norm_36, x2_9, x_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_30.run(buf72, arg176_1, arg177_1, arg178_1, arg179_1, buf69, arg180_1, arg181_1, arg182_1, arg183_1, buf58, 15680, stream=raw_stream0)
            del arg176_1
            del arg177_1
            del arg178_1
            del arg179_1
            del arg180_1
            del arg181_1
            del arg182_1
            del arg183_1
            del buf58
            del buf69
            assert_size_stride(arg184_1, (60, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_54], Original ATen: [aten.convolution]
            buf73 = extern_kernels.convolution(buf72, arg184_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf73, (1, 60, 28, 28), (47040, 1, 1680, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg184_1
            assert_size_stride(arg217_1, (20, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_63], Original ATen: [aten.convolution]
            buf84 = extern_kernels.convolution(buf72, arg217_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=20, bias=None)
            assert_tensor_metadata(buf84, (1, 20, 14, 14), (3920, 1, 280, 20), torch.float32, 'torch.ops.aten.convolution.default')
            del arg217_1
            del buf72
            assert_size_stride_grouped((arg185_1, arg186_1, arg187_1, arg188_1), ((60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf74 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [input_55, input_56], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_31.run(buf74, arg185_1, arg186_1, arg187_1, arg188_1, 47040, stream=raw_stream0)
            del arg185_1
            del arg186_1
            del arg187_1
            del arg188_1
            assert_size_stride_grouped((arg218_1, arg219_1, arg220_1, arg221_1), ((20, ), (20, ), (20, ), (20, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf85 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_32.run(buf85, arg218_1, arg219_1, arg220_1, arg221_1, 3920, stream=raw_stream0)
            del arg218_1
            del arg219_1
            del arg220_1
            del arg221_1
            assert_size_stride(arg189_1, (60, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57], Original ATen: [aten.convolution]
            buf75 = extern_kernels.convolution(buf74, arg189_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=60, bias=None)
            assert_tensor_metadata(buf75, (1, 60, 28, 28), (47040, 1, 1680, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg189_1
            assert_size_stride_grouped((arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1), ((60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf76 = buf75; del buf75  # reuse
            buf77 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [input_58, batch_norm_39, x2_10, x_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33.run(buf77, arg190_1, arg191_1, arg192_1, arg193_1, buf74, arg194_1, arg195_1, arg196_1, arg197_1, 47040, stream=raw_stream0)
            del arg190_1
            del arg191_1
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            del arg196_1
            del arg197_1
            del buf74
            assert_size_stride(arg222_1, (40, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_64, input_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf86 = extern_kernels.convolution(buf85, arg222_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf86, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg222_1
            del buf85
            assert_size_stride(arg198_1, (60, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_19, x_20], Original ATen: [aten.relu, aten.convolution]
            buf78 = extern_kernels.convolution(buf77, arg198_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=60, bias=None)
            assert_tensor_metadata(buf78, (1, 60, 14, 14), (11760, 1, 840, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg198_1
            del buf77
            assert_size_stride_grouped((arg199_1, arg200_1, arg201_1, arg202_1), ((60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf79 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [x_21], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_34.run(buf79, arg199_1, arg200_1, arg201_1, arg202_1, 11760, stream=raw_stream0)
            del arg199_1
            del arg200_1
            del arg201_1
            del arg202_1
            assert_size_stride(arg203_1, (40, 60, 1, 1), (60, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_21, input_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf80 = extern_kernels.convolution(buf79, arg203_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf80, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg203_1
            del buf79
            assert_size_stride_grouped((arg204_1, arg205_1, arg206_1, arg207_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [input_60], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf81, arg204_1, arg205_1, arg206_1, arg207_1, 7840, stream=raw_stream0)
            del arg204_1
            del arg205_1
            del arg206_1
            del arg207_1
            assert_size_stride(arg208_1, (40, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_61], Original ATen: [aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg208_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf82, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg208_1
            assert_size_stride_grouped((arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg223_1, arg224_1, arg225_1, arg226_1), ((40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = buf82; del buf82  # reuse
            buf87 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [input_62, batch_norm_43, x2_11, input_66, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_36.run(buf87, arg209_1, arg210_1, arg211_1, arg212_1, buf81, arg213_1, arg214_1, arg215_1, arg216_1, buf86, arg223_1, arg224_1, arg225_1, arg226_1, 7840, stream=raw_stream0)
            del arg209_1
            del arg210_1
            del arg211_1
            del arg212_1
            del arg213_1
            del arg214_1
            del arg215_1
            del arg216_1
            del arg223_1
            del arg224_1
            del arg225_1
            del arg226_1
            del buf81
            del buf86
            assert_size_stride(arg227_1, (52, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_67], Original ATen: [aten.convolution]
            buf88 = extern_kernels.convolution(buf87, arg227_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf88, (1, 52, 14, 14), (10192, 1, 728, 52), torch.float32, 'torch.ops.aten.convolution.default')
            del arg227_1
            assert_size_stride_grouped((arg228_1, arg229_1, arg230_1, arg231_1), ((52, ), (52, ), (52, ), (52, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf89 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [input_68, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_37.run(buf89, arg228_1, arg229_1, arg230_1, arg231_1, 10192, stream=raw_stream0)
            del arg228_1
            del arg229_1
            del arg230_1
            del arg231_1
            assert_size_stride(arg232_1, (52, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_70], Original ATen: [aten.convolution]
            buf90 = extern_kernels.convolution(buf89, arg232_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=52, bias=None)
            assert_tensor_metadata(buf90, (1, 52, 14, 14), (10192, 1, 728, 52), torch.float32, 'torch.ops.aten.convolution.default')
            del arg232_1
            assert_size_stride_grouped((arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1), ((52, ), (52, ), (52, ), (52, ), (52, ), (52, ), (52, ), (52, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf91 = buf90; del buf90  # reuse
            buf92 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_71, batch_norm_48, x2_12, x_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_38.run(buf92, arg233_1, arg234_1, arg235_1, arg236_1, buf89, arg237_1, arg238_1, arg239_1, arg240_1, 10192, stream=raw_stream0)
            del arg233_1
            del arg234_1
            del arg235_1
            del arg236_1
            del arg237_1
            del arg238_1
            del arg239_1
            del arg240_1
            del buf89
            assert_size_stride(arg241_1, (40, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_23, input_72], Original ATen: [aten.relu, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg241_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg241_1
            del buf92
            assert_size_stride_grouped((arg242_1, arg243_1, arg244_1, arg245_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [input_73], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf94, arg242_1, arg243_1, arg244_1, arg245_1, 7840, stream=raw_stream0)
            del arg242_1
            del arg243_1
            del arg244_1
            del arg245_1
            assert_size_stride(arg246_1, (40, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_74], Original ATen: [aten.convolution]
            buf95 = extern_kernels.convolution(buf94, arg246_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf95, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg246_1
            assert_size_stride_grouped((arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1), ((40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf96 = buf95; del buf95  # reuse
            buf97 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_75, batch_norm_51, x2_13, x_24], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_39.run(buf97, arg247_1, arg248_1, arg249_1, arg250_1, buf94, arg251_1, arg252_1, arg253_1, arg254_1, buf87, 7840, stream=raw_stream0)
            del arg247_1
            del arg248_1
            del arg249_1
            del arg250_1
            del arg251_1
            del arg252_1
            del arg253_1
            del arg254_1
            del buf87
            del buf94
            assert_size_stride(arg255_1, (60, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_76], Original ATen: [aten.convolution]
            buf98 = extern_kernels.convolution(buf97, arg255_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf98, (1, 60, 14, 14), (11760, 1, 840, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg255_1
            assert_size_stride_grouped((arg256_1, arg257_1, arg258_1, arg259_1), ((60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [input_77, input_78], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_40.run(buf99, arg256_1, arg257_1, arg258_1, arg259_1, 11760, stream=raw_stream0)
            del arg256_1
            del arg257_1
            del arg258_1
            del arg259_1
            assert_size_stride(arg260_1, (60, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_79], Original ATen: [aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg260_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=60, bias=None)
            assert_tensor_metadata(buf100, (1, 60, 14, 14), (11760, 1, 840, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg260_1
            assert_size_stride_grouped((arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1), ((60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf100; del buf100  # reuse
            buf102 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [input_80, batch_norm_54, x2_14, x_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41.run(buf102, arg261_1, arg262_1, arg263_1, arg264_1, buf99, arg265_1, arg266_1, arg267_1, arg268_1, 11760, stream=raw_stream0)
            del arg261_1
            del arg262_1
            del arg263_1
            del arg264_1
            del arg265_1
            del arg266_1
            del arg267_1
            del arg268_1
            del buf99
            assert_size_stride(arg269_1, (40, 60, 1, 1), (60, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_25, input_81], Original ATen: [aten.relu, aten.convolution]
            buf103 = extern_kernels.convolution(buf102, arg269_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf103, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg269_1
            del buf102
            assert_size_stride_grouped((arg270_1, arg271_1, arg272_1, arg273_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf104 = buf103; del buf103  # reuse
            # Topologically Sorted Source Nodes: [input_82], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf104, arg270_1, arg271_1, arg272_1, arg273_1, 7840, stream=raw_stream0)
            del arg270_1
            del arg271_1
            del arg272_1
            del arg273_1
            assert_size_stride(arg274_1, (40, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_83], Original ATen: [aten.convolution]
            buf105 = extern_kernels.convolution(buf104, arg274_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf105, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg274_1
            assert_size_stride_grouped((arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1), ((40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf106 = buf105; del buf105  # reuse
            buf107 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [input_84, batch_norm_57, x2_15, x_26], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_39.run(buf107, arg275_1, arg276_1, arg277_1, arg278_1, buf104, arg279_1, arg280_1, arg281_1, arg282_1, buf97, 7840, stream=raw_stream0)
            del arg275_1
            del arg276_1
            del arg277_1
            del arg278_1
            del arg279_1
            del arg280_1
            del arg281_1
            del arg282_1
            del buf104
            del buf97
            assert_size_stride(arg283_1, (60, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_85], Original ATen: [aten.convolution]
            buf108 = extern_kernels.convolution(buf107, arg283_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf108, (1, 60, 14, 14), (11760, 1, 840, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg283_1
            assert_size_stride_grouped((arg284_1, arg285_1, arg286_1, arg287_1), ((60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf109 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_86, input_87], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_40.run(buf109, arg284_1, arg285_1, arg286_1, arg287_1, 11760, stream=raw_stream0)
            del arg284_1
            del arg285_1
            del arg286_1
            del arg287_1
            assert_size_stride(arg288_1, (60, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten.convolution]
            buf110 = extern_kernels.convolution(buf109, arg288_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=60, bias=None)
            assert_tensor_metadata(buf110, (1, 60, 14, 14), (11760, 1, 840, 60), torch.float32, 'torch.ops.aten.convolution.default')
            del arg288_1
            assert_size_stride_grouped((arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1), ((60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, ), (60, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf111 = buf110; del buf110  # reuse
            buf112 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [input_89, batch_norm_60, x2_16, x_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_41.run(buf112, arg289_1, arg290_1, arg291_1, arg292_1, buf109, arg293_1, arg294_1, arg295_1, arg296_1, 11760, stream=raw_stream0)
            del arg289_1
            del arg290_1
            del arg291_1
            del arg292_1
            del arg293_1
            del arg294_1
            del arg295_1
            del arg296_1
            del buf109
            assert_size_stride(arg297_1, (40, 60, 1, 1), (60, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_27, input_90], Original ATen: [aten.relu, aten.convolution]
            buf113 = extern_kernels.convolution(buf112, arg297_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf113, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg297_1
            del buf112
            assert_size_stride_grouped((arg298_1, arg299_1, arg300_1, arg301_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf114 = buf113; del buf113  # reuse
            # Topologically Sorted Source Nodes: [input_91], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf114, arg298_1, arg299_1, arg300_1, arg301_1, 7840, stream=raw_stream0)
            del arg298_1
            del arg299_1
            del arg300_1
            del arg301_1
            assert_size_stride(arg302_1, (40, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_92], Original ATen: [aten.convolution]
            buf115 = extern_kernels.convolution(buf114, arg302_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf115, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg302_1
            assert_size_stride_grouped((arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1), ((40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf116 = buf115; del buf115  # reuse
            buf117 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [input_93, batch_norm_63, x2_17, x_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_39.run(buf117, arg303_1, arg304_1, arg305_1, arg306_1, buf114, arg307_1, arg308_1, arg309_1, arg310_1, buf107, 7840, stream=raw_stream0)
            del arg303_1
            del arg304_1
            del arg305_1
            del arg306_1
            del arg307_1
            del arg308_1
            del arg309_1
            del arg310_1
            del buf107
            del buf114
            assert_size_stride(arg311_1, (120, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_94], Original ATen: [aten.convolution]
            buf118 = extern_kernels.convolution(buf117, arg311_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf118, (1, 120, 14, 14), (23520, 1, 1680, 120), torch.float32, 'torch.ops.aten.convolution.default')
            del arg311_1
            assert_size_stride(arg343_1, (40, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_103], Original ATen: [aten.convolution]
            buf131 = extern_kernels.convolution(buf117, arg343_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=40, bias=None)
            assert_tensor_metadata(buf131, (1, 40, 14, 14), (7840, 1, 560, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg343_1
            del buf117
            assert_size_stride_grouped((arg312_1, arg313_1, arg314_1, arg315_1), ((120, ), (120, ), (120, ), (120, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf119 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [input_95, input_96], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_42.run(buf119, arg312_1, arg313_1, arg314_1, arg315_1, 23520, stream=raw_stream0)
            del arg312_1
            del arg313_1
            del arg314_1
            del arg315_1
            assert_size_stride_grouped((arg344_1, arg345_1, arg346_1, arg347_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_104], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf132, arg344_1, arg345_1, arg346_1, arg347_1, 7840, stream=raw_stream0)
            del arg344_1
            del arg345_1
            del arg346_1
            del arg347_1
            assert_size_stride(arg316_1, (120, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_97], Original ATen: [aten.convolution]
            buf120 = extern_kernels.convolution(buf119, arg316_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=120, bias=None)
            assert_tensor_metadata(buf120, (1, 120, 14, 14), (23520, 1, 1680, 120), torch.float32, 'torch.ops.aten.convolution.default')
            del arg316_1
            assert_size_stride_grouped((arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1), ((120, ), (120, ), (120, ), (120, ), (120, ), (120, ), (120, ), (120, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf121 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [input_98, batch_norm_66, x2_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_43.run(buf121, arg317_1, arg318_1, arg319_1, arg320_1, buf119, arg321_1, arg322_1, arg323_1, arg324_1, 23520, stream=raw_stream0)
            del arg317_1
            del arg318_1
            del arg319_1
            del arg320_1
            del arg321_1
            del arg322_1
            del arg323_1
            del arg324_1
            del buf119
            assert_size_stride(arg348_1, (56, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf133 = extern_kernels.convolution(buf132, arg348_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf133, (1, 56, 14, 14), (10976, 1, 784, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg348_1
            del buf132
            buf122 = empty_strided_cuda((1, 120, 1, 1, 2), (240, 1, 240, 240, 120), torch.float32)
            # Topologically Sorted Source Nodes: [x_29, x_se_8], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_relu_44.run(buf121, buf122, 240, 98, stream=raw_stream0)
            buf123 = empty_strided_cuda((1, 120, 1, 1), (120, 1, 120, 120), torch.float32)
            # Topologically Sorted Source Nodes: [x_29, x_se_8], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_relu_45.run(buf122, buf123, 120, 2, stream=raw_stream0)
            assert_size_stride(arg325_1, (32, 120, 1, 1), (120, 1, 1, 1), 'input')
            buf124 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [x_29, x_se_8, v_4, getitem_8, flatten_9, mul_6, y_8], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_relu_sum_unsqueeze_view_46.run(buf123, arg325_1, buf124, 32, 120, stream=raw_stream0)
            del arg325_1
            assert_size_stride_grouped((arg326_1, arg327_1), ((32, ), (120, 32, 1, 1)), ((1, ), (32, 1, 1, 1)), 'input')
            buf125 = reinterpret_tensor(buf123, (1, 120), (120, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [y_9, x_se_9, x_se_10, mul_7, flatten_11, y_10], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_47.run(buf124, arg326_1, arg327_1, buf125, 120, 32, stream=raw_stream0)
            del arg326_1
            del arg327_1
            del buf124
            assert_size_stride(arg328_1, (120, ), (1, ), 'input')
            buf126 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [x_29, y_11, x_se_11, hardsigmoid_2, x_30], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_48.run(buf126, buf125, arg328_1, 23520, stream=raw_stream0)
            del arg328_1
            del buf125
            assert_size_stride(arg329_1, (56, 120, 1, 1), (120, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_29, y_11, x_se_11, hardsigmoid_2, x_30, input_99], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf127 = extern_kernels.convolution(buf126, arg329_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf127, (1, 56, 14, 14), (10976, 1, 784, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg329_1
            del buf126
            assert_size_stride_grouped((arg330_1, arg331_1, arg332_1, arg333_1), ((56, ), (56, ), (56, ), (56, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf128 = buf127; del buf127  # reuse
            # Topologically Sorted Source Nodes: [input_100], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_49.run(buf128, arg330_1, arg331_1, arg332_1, arg333_1, 10976, stream=raw_stream0)
            del arg330_1
            del arg331_1
            del arg332_1
            del arg333_1
            assert_size_stride(arg334_1, (56, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_101], Original ATen: [aten.convolution]
            buf129 = extern_kernels.convolution(buf128, arg334_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=56, bias=None)
            assert_tensor_metadata(buf129, (1, 56, 14, 14), (10976, 1, 784, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg334_1
            assert_size_stride_grouped((arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg349_1, arg350_1, arg351_1, arg352_1), ((56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf130 = buf129; del buf129  # reuse
            buf134 = buf130; del buf130  # reuse
            # Topologically Sorted Source Nodes: [input_102, batch_norm_69, x2_19, input_106, x_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_50.run(buf134, arg335_1, arg336_1, arg337_1, arg338_1, buf128, arg339_1, arg340_1, arg341_1, arg342_1, buf133, arg349_1, arg350_1, arg351_1, arg352_1, 10976, stream=raw_stream0)
            del arg335_1
            del arg336_1
            del arg337_1
            del arg338_1
            del arg339_1
            del arg340_1
            del arg341_1
            del arg342_1
            del arg349_1
            del arg350_1
            del arg351_1
            del arg352_1
            del buf128
            del buf133
            assert_size_stride(arg353_1, (168, 56, 1, 1), (56, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_107], Original ATen: [aten.convolution]
            buf135 = extern_kernels.convolution(buf134, arg353_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf135, (1, 168, 14, 14), (32928, 1, 2352, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg353_1
            assert_size_stride_grouped((arg354_1, arg355_1, arg356_1, arg357_1), ((168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf136 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [input_108, input_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_51.run(buf136, arg354_1, arg355_1, arg356_1, arg357_1, 32928, stream=raw_stream0)
            del arg354_1
            del arg355_1
            del arg356_1
            del arg357_1
            assert_size_stride(arg358_1, (168, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten.convolution]
            buf137 = extern_kernels.convolution(buf136, arg358_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=168, bias=None)
            assert_tensor_metadata(buf137, (1, 168, 14, 14), (32928, 1, 2352, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg358_1
            assert_size_stride_grouped((arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1), ((168, ), (168, ), (168, ), (168, ), (168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf138 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [input_111, batch_norm_74, x2_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_52.run(buf138, arg359_1, arg360_1, arg361_1, arg362_1, buf136, arg363_1, arg364_1, arg365_1, arg366_1, 32928, stream=raw_stream0)
            del arg359_1
            del arg360_1
            del arg361_1
            del arg362_1
            del arg363_1
            del arg364_1
            del arg365_1
            del arg366_1
            del buf136
            buf139 = empty_strided_cuda((1, 168, 1, 1, 2), (336, 1, 336, 336, 168), torch.float32)
            # Topologically Sorted Source Nodes: [x_32, x_se_12], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_relu_53.run(buf138, buf139, 336, 98, stream=raw_stream0)
            buf140 = empty_strided_cuda((1, 168, 1, 1), (168, 1, 168, 168), torch.float32)
            # Topologically Sorted Source Nodes: [x_32, x_se_12], Original ATen: [aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_relu_54.run(buf139, buf140, 168, 2, stream=raw_stream0)
            del buf139
            assert_size_stride(arg367_1, (44, 168, 1, 1), (168, 1, 1, 1), 'input')
            buf141 = empty_strided_cuda((1, 44), (44, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_32, x_se_12, v_6, getitem_12, flatten_13, mul_9, y_12], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_relu_sum_unsqueeze_view_55.run(buf140, arg367_1, buf141, 44, 168, stream=raw_stream0)
            del arg367_1
            assert_size_stride_grouped((arg368_1, arg369_1), ((44, ), (168, 44, 1, 1)), ((1, ), (44, 1, 1, 1)), 'input')
            buf142 = reinterpret_tensor(buf140, (1, 168), (168, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [y_13, x_se_13, x_se_14, mul_10, flatten_15, y_14], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56.run(buf141, arg368_1, arg369_1, buf142, 168, 44, stream=raw_stream0)
            del arg368_1
            del arg369_1
            assert_size_stride(arg370_1, (168, ), (1, ), 'input')
            buf143 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [x_32, y_15, x_se_15, hardsigmoid_3, x_33], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_57.run(buf143, buf142, arg370_1, 32928, stream=raw_stream0)
            del arg370_1
            assert_size_stride(arg371_1, (56, 168, 1, 1), (168, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_32, y_15, x_se_15, hardsigmoid_3, x_33, input_112], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf144 = extern_kernels.convolution(buf143, arg371_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf144, (1, 56, 14, 14), (10976, 1, 784, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg371_1
            del buf143
            assert_size_stride_grouped((arg372_1, arg373_1, arg374_1, arg375_1), ((56, ), (56, ), (56, ), (56, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf145 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [input_113], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_49.run(buf145, arg372_1, arg373_1, arg374_1, arg375_1, 10976, stream=raw_stream0)
            del arg372_1
            del arg373_1
            del arg374_1
            del arg375_1
            assert_size_stride(arg376_1, (56, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114], Original ATen: [aten.convolution]
            buf146 = extern_kernels.convolution(buf145, arg376_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=56, bias=None)
            assert_tensor_metadata(buf146, (1, 56, 14, 14), (10976, 1, 784, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg376_1
            assert_size_stride_grouped((arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1), ((56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, ), (56, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf147 = buf146; del buf146  # reuse
            buf148 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [input_115, batch_norm_77, x2_21, x_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_58.run(buf148, arg377_1, arg378_1, arg379_1, arg380_1, buf145, arg381_1, arg382_1, arg383_1, arg384_1, buf134, 10976, stream=raw_stream0)
            del arg377_1
            del arg378_1
            del arg379_1
            del arg380_1
            del arg381_1
            del arg382_1
            del arg383_1
            del arg384_1
            del buf134
            del buf145
            assert_size_stride(arg385_1, (168, 56, 1, 1), (56, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_116], Original ATen: [aten.convolution]
            buf149 = extern_kernels.convolution(buf148, arg385_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf149, (1, 168, 14, 14), (32928, 1, 2352, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg385_1
            assert_size_stride(arg422_1, (56, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_125], Original ATen: [aten.convolution]
            buf164 = extern_kernels.convolution(buf148, arg422_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=56, bias=None)
            assert_tensor_metadata(buf164, (1, 56, 7, 7), (2744, 1, 392, 56), torch.float32, 'torch.ops.aten.convolution.default')
            del arg422_1
            del buf148
            assert_size_stride_grouped((arg386_1, arg387_1, arg388_1, arg389_1), ((168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf150 = buf149; del buf149  # reuse
            # Topologically Sorted Source Nodes: [input_117, input_118], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_51.run(buf150, arg386_1, arg387_1, arg388_1, arg389_1, 32928, stream=raw_stream0)
            del arg386_1
            del arg387_1
            del arg388_1
            del arg389_1
            assert_size_stride_grouped((arg423_1, arg424_1, arg425_1, arg426_1), ((56, ), (56, ), (56, ), (56, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf165 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_126], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_59.run(buf165, arg423_1, arg424_1, arg425_1, arg426_1, 2744, stream=raw_stream0)
            del arg423_1
            del arg424_1
            del arg425_1
            del arg426_1
            assert_size_stride(arg390_1, (168, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_119], Original ATen: [aten.convolution]
            buf151 = extern_kernels.convolution(buf150, arg390_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=168, bias=None)
            assert_tensor_metadata(buf151, (1, 168, 14, 14), (32928, 1, 2352, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg390_1
            assert_size_stride_grouped((arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1), ((168, ), (168, ), (168, ), (168, ), (168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf152 = buf151; del buf151  # reuse
            buf153 = buf152; del buf152  # reuse
            # Topologically Sorted Source Nodes: [input_120, batch_norm_80, x2_22, x_35], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_60.run(buf153, arg391_1, arg392_1, arg393_1, arg394_1, buf150, arg395_1, arg396_1, arg397_1, arg398_1, 32928, stream=raw_stream0)
            del arg391_1
            del arg392_1
            del arg393_1
            del arg394_1
            del arg395_1
            del arg396_1
            del arg397_1
            del arg398_1
            del buf150
            assert_size_stride(arg427_1, (80, 56, 1, 1), (56, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_126, input_127], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf166 = extern_kernels.convolution(buf165, arg427_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf166, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg427_1
            del buf165
            assert_size_stride(arg399_1, (168, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [x_35, x_36], Original ATen: [aten.relu, aten.convolution]
            buf154 = extern_kernels.convolution(buf153, arg399_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=168, bias=None)
            assert_tensor_metadata(buf154, (1, 168, 7, 7), (8232, 1, 1176, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg399_1
            del buf153
            assert_size_stride_grouped((arg400_1, arg401_1, arg402_1, arg403_1), ((168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf155 = buf154; del buf154  # reuse
            buf156 = reinterpret_tensor(buf142, (1, 168, 1, 1), (168, 1, 168, 168), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [x_37, x_se_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_61.run(buf155, arg400_1, arg401_1, arg402_1, arg403_1, buf156, 168, 49, stream=raw_stream0)
            del arg400_1
            del arg401_1
            del arg402_1
            del arg403_1
            assert_size_stride(arg404_1, (44, 168, 1, 1), (168, 1, 1, 1), 'input')
            buf157 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [x_se_16, v_8, getitem_16, flatten_17, mul_12, y_16], Original ATen: [aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_sum_unsqueeze_view_62.run(buf156, arg404_1, buf157, 44, 168, stream=raw_stream0)
            del arg404_1
            assert_size_stride_grouped((arg405_1, arg406_1), ((44, ), (168, 44, 1, 1)), ((1, ), (44, 1, 1, 1)), 'input')
            buf158 = reinterpret_tensor(buf156, (1, 168), (168, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [y_17, x_se_17, x_se_18, mul_13, flatten_19, y_18], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_56.run(buf157, arg405_1, arg406_1, buf158, 168, 44, stream=raw_stream0)
            del arg405_1
            del arg406_1
            del buf157
            assert_size_stride(arg407_1, (168, ), (1, ), 'input')
            buf159 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [y_19, x_se_19, hardsigmoid_4, x_38], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_unsqueeze_63.run(buf159, buf158, arg407_1, 8232, stream=raw_stream0)
            del arg407_1
            del buf158
            assert_size_stride(arg408_1, (80, 168, 1, 1), (168, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [y_19, x_se_19, hardsigmoid_4, x_38, input_121], Original ATen: [aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf160 = extern_kernels.convolution(buf159, arg408_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf160, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg408_1
            del buf159
            assert_size_stride_grouped((arg409_1, arg410_1, arg411_1, arg412_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf161 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [input_122], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_64.run(buf161, arg409_1, arg410_1, arg411_1, arg412_1, 3920, stream=raw_stream0)
            del arg409_1
            del arg410_1
            del arg411_1
            del arg412_1
            assert_size_stride(arg413_1, (80, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123], Original ATen: [aten.convolution]
            buf162 = extern_kernels.convolution(buf161, arg413_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf162, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg413_1
            assert_size_stride_grouped((arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg428_1, arg429_1, arg430_1, arg431_1), ((80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf163 = buf162; del buf162  # reuse
            buf167 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_124, batch_norm_84, x2_23, input_128, x_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_65.run(buf167, arg414_1, arg415_1, arg416_1, arg417_1, buf161, arg418_1, arg419_1, arg420_1, arg421_1, buf166, arg428_1, arg429_1, arg430_1, arg431_1, 3920, stream=raw_stream0)
            del arg414_1
            del arg415_1
            del arg416_1
            del arg417_1
            del arg418_1
            del arg419_1
            del arg420_1
            del arg421_1
            del arg428_1
            del arg429_1
            del arg430_1
            del arg431_1
            del buf161
            del buf166
            assert_size_stride(arg432_1, (240, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129], Original ATen: [aten.convolution]
            buf168 = extern_kernels.convolution(buf167, arg432_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf168, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg432_1
            assert_size_stride_grouped((arg433_1, arg434_1, arg435_1, arg436_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf169 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [input_130, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_66.run(buf169, arg433_1, arg434_1, arg435_1, arg436_1, 11760, stream=raw_stream0)
            del arg433_1
            del arg434_1
            del arg435_1
            del arg436_1
            assert_size_stride(arg437_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132], Original ATen: [aten.convolution]
            buf170 = extern_kernels.convolution(buf169, arg437_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf170, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg437_1
            assert_size_stride_grouped((arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1), ((240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf171 = buf170; del buf170  # reuse
            buf172 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [input_133, batch_norm_89, x2_24, x_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67.run(buf172, arg438_1, arg439_1, arg440_1, arg441_1, buf169, arg442_1, arg443_1, arg444_1, arg445_1, 11760, stream=raw_stream0)
            del arg438_1
            del arg439_1
            del arg440_1
            del arg441_1
            del arg442_1
            del arg443_1
            del arg444_1
            del arg445_1
            del buf169
            assert_size_stride(arg446_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_40, input_134], Original ATen: [aten.relu, aten.convolution]
            buf173 = extern_kernels.convolution(buf172, arg446_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf173, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg446_1
            del buf172
            assert_size_stride_grouped((arg447_1, arg448_1, arg449_1, arg450_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf174 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [input_135], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_64.run(buf174, arg447_1, arg448_1, arg449_1, arg450_1, 3920, stream=raw_stream0)
            del arg447_1
            del arg448_1
            del arg449_1
            del arg450_1
            assert_size_stride(arg451_1, (80, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_136], Original ATen: [aten.convolution]
            buf175 = extern_kernels.convolution(buf174, arg451_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf175, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg451_1
            assert_size_stride_grouped((arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1), ((80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf176 = buf175; del buf175  # reuse
            buf177 = buf176; del buf176  # reuse
            # Topologically Sorted Source Nodes: [input_137, batch_norm_92, x2_25, x_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf177, arg452_1, arg453_1, arg454_1, arg455_1, buf174, arg456_1, arg457_1, arg458_1, arg459_1, buf167, 3920, stream=raw_stream0)
            del arg452_1
            del arg453_1
            del arg454_1
            del arg455_1
            del arg456_1
            del arg457_1
            del arg458_1
            del arg459_1
            del buf167
            del buf174
            assert_size_stride(arg460_1, (240, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138], Original ATen: [aten.convolution]
            buf178 = extern_kernels.convolution(buf177, arg460_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf178, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg460_1
            assert_size_stride_grouped((arg461_1, arg462_1, arg463_1, arg464_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf179 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [input_139, input_140], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_66.run(buf179, arg461_1, arg462_1, arg463_1, arg464_1, 11760, stream=raw_stream0)
            del arg461_1
            del arg462_1
            del arg463_1
            del arg464_1
            assert_size_stride(arg465_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141], Original ATen: [aten.convolution]
            buf180 = extern_kernels.convolution(buf179, arg465_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf180, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg465_1
            assert_size_stride_grouped((arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1), ((240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf181 = buf180; del buf180  # reuse
            buf182 = reinterpret_tensor(buf122, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_142, batch_norm_95, x2_26, x_42, x_se_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69.run(buf181, arg466_1, arg467_1, arg468_1, arg469_1, buf179, arg470_1, arg471_1, arg472_1, arg473_1, buf182, 240, 49, stream=raw_stream0)
            del arg466_1
            del arg467_1
            del arg468_1
            del arg469_1
            del arg470_1
            del arg471_1
            del arg472_1
            del arg473_1
            del buf179
            assert_size_stride(arg474_1, (60, 240, 1, 1), (240, 1, 1, 1), 'input')
            buf183 = empty_strided_cuda((1, 60), (60, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_42, x_se_20, v_10, getitem_20, flatten_21, mul_15, y_20], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70.run(buf182, arg474_1, buf183, 60, 240, stream=raw_stream0)
            del arg474_1
            assert_size_stride_grouped((arg475_1, arg476_1), ((60, ), (240, 60, 1, 1)), ((1, ), (60, 1, 1, 1)), 'input')
            buf184 = reinterpret_tensor(buf182, (1, 240), (240, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [y_21, x_se_21, x_se_22, mul_16, flatten_23, y_22], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71.run(buf183, arg475_1, arg476_1, buf184, 240, 60, stream=raw_stream0)
            del arg475_1
            del arg476_1
            assert_size_stride(arg477_1, (240, ), (1, ), 'input')
            buf185 = buf181; del buf181  # reuse
            # Topologically Sorted Source Nodes: [x_42, y_23, x_se_23, hardsigmoid_5, x_43], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72.run(buf185, buf184, arg477_1, 11760, stream=raw_stream0)
            del arg477_1
            assert_size_stride(arg478_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_42, y_23, x_se_23, hardsigmoid_5, x_43, input_143], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf186 = extern_kernels.convolution(buf185, arg478_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf186, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg478_1
            del buf185
            assert_size_stride_grouped((arg479_1, arg480_1, arg481_1, arg482_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf187 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_144], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_64.run(buf187, arg479_1, arg480_1, arg481_1, arg482_1, 3920, stream=raw_stream0)
            del arg479_1
            del arg480_1
            del arg481_1
            del arg482_1
            assert_size_stride(arg483_1, (80, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_145], Original ATen: [aten.convolution]
            buf188 = extern_kernels.convolution(buf187, arg483_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf188, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg483_1
            assert_size_stride_grouped((arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1), ((80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf189 = buf188; del buf188  # reuse
            buf190 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_146, batch_norm_98, x2_27, x_44], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf190, arg484_1, arg485_1, arg486_1, arg487_1, buf187, arg488_1, arg489_1, arg490_1, arg491_1, buf177, 3920, stream=raw_stream0)
            del arg484_1
            del arg485_1
            del arg486_1
            del arg487_1
            del arg488_1
            del arg489_1
            del arg490_1
            del arg491_1
            del buf177
            del buf187
            assert_size_stride(arg492_1, (240, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147], Original ATen: [aten.convolution]
            buf191 = extern_kernels.convolution(buf190, arg492_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf191, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg492_1
            assert_size_stride_grouped((arg493_1, arg494_1, arg495_1, arg496_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf192 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [input_148, input_149], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_66.run(buf192, arg493_1, arg494_1, arg495_1, arg496_1, 11760, stream=raw_stream0)
            del arg493_1
            del arg494_1
            del arg495_1
            del arg496_1
            assert_size_stride(arg497_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_150], Original ATen: [aten.convolution]
            buf193 = extern_kernels.convolution(buf192, arg497_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf193, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg497_1
            assert_size_stride_grouped((arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1), ((240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf194 = buf193; del buf193  # reuse
            buf195 = buf194; del buf194  # reuse
            # Topologically Sorted Source Nodes: [input_151, batch_norm_101, x2_28, x_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_67.run(buf195, arg498_1, arg499_1, arg500_1, arg501_1, buf192, arg502_1, arg503_1, arg504_1, arg505_1, 11760, stream=raw_stream0)
            del arg498_1
            del arg499_1
            del arg500_1
            del arg501_1
            del arg502_1
            del arg503_1
            del arg504_1
            del arg505_1
            del buf192
            assert_size_stride(arg506_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_45, input_152], Original ATen: [aten.relu, aten.convolution]
            buf196 = extern_kernels.convolution(buf195, arg506_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf196, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg506_1
            del buf195
            assert_size_stride_grouped((arg507_1, arg508_1, arg509_1, arg510_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf197 = buf196; del buf196  # reuse
            # Topologically Sorted Source Nodes: [input_153], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_64.run(buf197, arg507_1, arg508_1, arg509_1, arg510_1, 3920, stream=raw_stream0)
            del arg507_1
            del arg508_1
            del arg509_1
            del arg510_1
            assert_size_stride(arg511_1, (80, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_154], Original ATen: [aten.convolution]
            buf198 = extern_kernels.convolution(buf197, arg511_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf198, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg511_1
            assert_size_stride_grouped((arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1), ((80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf199 = buf198; del buf198  # reuse
            buf200 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [input_155, batch_norm_104, x2_29, x_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf200, arg512_1, arg513_1, arg514_1, arg515_1, buf197, arg516_1, arg517_1, arg518_1, arg519_1, buf190, 3920, stream=raw_stream0)
            del arg512_1
            del arg513_1
            del arg514_1
            del arg515_1
            del arg516_1
            del arg517_1
            del arg518_1
            del arg519_1
            del buf190
            del buf197
            assert_size_stride(arg520_1, (240, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156], Original ATen: [aten.convolution]
            buf201 = extern_kernels.convolution(buf200, arg520_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf201, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg520_1
            assert_size_stride_grouped((arg521_1, arg522_1, arg523_1, arg524_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf202 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [input_157, input_158], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_66.run(buf202, arg521_1, arg522_1, arg523_1, arg524_1, 11760, stream=raw_stream0)
            del arg521_1
            del arg522_1
            del arg523_1
            del arg524_1
            assert_size_stride(arg525_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_159], Original ATen: [aten.convolution]
            buf203 = extern_kernels.convolution(buf202, arg525_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf203, (1, 240, 7, 7), (11760, 1, 1680, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg525_1
            assert_size_stride_grouped((arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1), ((240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf204 = buf203; del buf203  # reuse
            buf205 = reinterpret_tensor(buf184, (1, 240, 1, 1), (240, 1, 240, 240), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [input_160, batch_norm_107, x2_30, x_47, x_se_24], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_69.run(buf204, arg526_1, arg527_1, arg528_1, arg529_1, buf202, arg530_1, arg531_1, arg532_1, arg533_1, buf205, 240, 49, stream=raw_stream0)
            del arg526_1
            del arg527_1
            del arg528_1
            del arg529_1
            del arg530_1
            del arg531_1
            del arg532_1
            del arg533_1
            del buf202
            assert_size_stride(arg534_1, (60, 240, 1, 1), (240, 1, 1, 1), 'input')
            buf206 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [x_47, x_se_24, v_12, getitem_24, flatten_25, mul_18, y_24], Original ATen: [aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_mul_relu_sum_unsqueeze_view_70.run(buf205, arg534_1, buf206, 60, 240, stream=raw_stream0)
            del arg534_1
            assert_size_stride_grouped((arg535_1, arg536_1), ((60, ), (240, 60, 1, 1)), ((1, ), (60, 1, 1, 1)), 'input')
            buf207 = reinterpret_tensor(buf205, (1, 240), (240, 1), 0); del buf205  # reuse
            # Topologically Sorted Source Nodes: [y_25, x_se_25, x_se_26, mul_19, flatten_27, y_26], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_mul_relu_squeeze_sum_unsqueeze_view_71.run(buf206, arg535_1, arg536_1, buf207, 240, 60, stream=raw_stream0)
            del arg535_1
            del arg536_1
            del buf206
            assert_size_stride(arg537_1, (240, ), (1, ), 'input')
            buf208 = buf204; del buf204  # reuse
            # Topologically Sorted Source Nodes: [x_47, y_27, x_se_27, hardsigmoid_6, x_48], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_hardsigmoid_mul_relu_unsqueeze_72.run(buf208, buf207, arg537_1, 11760, stream=raw_stream0)
            del arg537_1
            del buf207
            assert_size_stride(arg538_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_47, y_27, x_se_27, hardsigmoid_6, x_48, input_161], Original ATen: [aten.relu, aten.add, aten.unsqueeze, aten.hardsigmoid, aten.mul, aten.convolution]
            buf209 = extern_kernels.convolution(buf208, arg538_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf209, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg538_1
            del buf208
            assert_size_stride_grouped((arg539_1, arg540_1, arg541_1, arg542_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf210 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [input_162], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_64.run(buf210, arg539_1, arg540_1, arg541_1, arg542_1, 3920, stream=raw_stream0)
            del arg539_1
            del arg540_1
            del arg541_1
            del arg542_1
            assert_size_stride(arg543_1, (80, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_163], Original ATen: [aten.convolution]
            buf211 = extern_kernels.convolution(buf210, arg543_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=80, bias=None)
            assert_tensor_metadata(buf211, (1, 80, 7, 7), (3920, 1, 560, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg543_1
            assert_size_stride_grouped((arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1), ((80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf212 = buf211; del buf211  # reuse
            buf213 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [input_164, batch_norm_110, x2_31, x_49], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_68.run(buf213, arg544_1, arg545_1, arg546_1, arg547_1, buf210, arg548_1, arg549_1, arg550_1, arg551_1, buf200, 3920, stream=raw_stream0)
            del arg544_1
            del arg545_1
            del arg546_1
            del arg547_1
            del arg548_1
            del arg549_1
            del arg550_1
            del arg551_1
            del buf200
            del buf210
            assert_size_stride(arg552_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_49, x_50], Original ATen: [aten.add, aten.convolution]
            buf214 = extern_kernels.convolution(buf213, arg552_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf214, (1, 480, 7, 7), (23520, 1, 3360, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg552_1
            del buf213
            assert_size_stride_grouped((arg553_1, arg554_1, arg555_1, arg556_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf215 = empty_strided_cuda((1, 480, 1, 1), (480, 1, 480, 480), torch.float32)
            # Topologically Sorted Source Nodes: [x_51, x_52, x_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_73.run(buf214, arg553_1, arg554_1, arg555_1, arg556_1, buf215, 480, 49, stream=raw_stream0)
            del arg553_1
            del arg554_1
            del arg555_1
            del arg556_1
            del buf214
            assert_size_stride_grouped((arg557_1, arg558_1), ((1280, 480, 1, 1), (1280, )), ((480, 1, 1, 1), (1, )), 'input')
            buf216 = empty_strided_cuda((1, 1280), (1280, 1), torch.float32)
            buf217 = reinterpret_tensor(buf216, (1, 1280, 1, 1), (1280, 1, 1280, 1280), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [x_51, x_52, x_53, v_14, getitem_28, flatten_29, mul_21, y_28, y_29, x_54, x_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean, aten.view, aten.unsqueeze, aten.mul, aten.sum, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_mul_relu_sum_unsqueeze_view_74.run(buf217, buf215, arg557_1, arg558_1, 1280, 480, stream=raw_stream0)
            del arg557_1
            del arg558_1
            del buf215
            assert_size_stride_grouped((arg560_1, arg559_1), ((1000, ), (1000, 1280)), ((1, ), (1280, 1)), 'input')
            buf218 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [y_29, x_54, x_55, x_58], Original ATen: [aten.add, aten.unsqueeze, aten.relu, aten.squeeze, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg560_1, reinterpret_tensor(buf217, (1, 1280), (0, 1), 0), reinterpret_tensor(arg559_1, (1280, 1000), (1, 1280), 0), alpha=1, beta=1, out=buf218)
            del arg559_1
            del arg560_1
            del buf217
        return (buf218, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((8, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((4, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((4, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((8, 4, 1, 1), (4, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((8, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((12, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((12, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((12, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((12, 12, 1, 1), (12, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((12, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((8, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((12, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((20, 12, 1, 1), (12, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((20, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((12, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((12, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((20, 12, 1, 1), (12, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((20, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((20, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((8, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((20, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((20, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((20, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((12, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((12, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((20, 12, 1, 1), (12, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((32, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((32, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((8, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((8, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((32, 8, 1, 1), (8, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((20, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((20, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((60, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((60, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((60, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((40, 60, 1, 1), (60, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((40, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((20, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((40, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((52, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((52, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((52, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((40, 52, 1, 1), (52, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((40, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((60, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((60, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((40, 60, 1, 1), (60, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((40, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((60, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((60, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((40, 60, 1, 1), (60, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((40, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((120, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((120, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((32, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((120, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((120, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((56, 120, 1, 1), (120, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((56, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((40, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((56, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((168, 56, 1, 1), (56, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg358_1 = rand_strided((168, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg359_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg360_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg361_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg362_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg363_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg364_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg365_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg366_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg367_1 = rand_strided((44, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg368_1 = rand_strided((44, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg369_1 = rand_strided((168, 44, 1, 1), (44, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg370_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg371_1 = rand_strided((56, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg372_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg373_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg374_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg375_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg376_1 = rand_strided((56, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg377_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg378_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg379_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg380_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg381_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg382_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg383_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg384_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg385_1 = rand_strided((168, 56, 1, 1), (56, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg386_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg387_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg388_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg389_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg390_1 = rand_strided((168, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg391_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg392_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg393_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg394_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg395_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg396_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg397_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg398_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg399_1 = rand_strided((168, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg400_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg401_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg402_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg403_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg404_1 = rand_strided((44, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg405_1 = rand_strided((44, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg406_1 = rand_strided((168, 44, 1, 1), (44, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg407_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg408_1 = rand_strided((80, 168, 1, 1), (168, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg409_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg410_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg411_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg412_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg413_1 = rand_strided((80, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg414_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg415_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg416_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg417_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg418_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg419_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg420_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg421_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg422_1 = rand_strided((56, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg423_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg424_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg425_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg426_1 = rand_strided((56, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg427_1 = rand_strided((80, 56, 1, 1), (56, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg428_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg429_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg430_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg431_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg432_1 = rand_strided((240, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg433_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg434_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg435_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg436_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg437_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg438_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg439_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg440_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg441_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg442_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg443_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg444_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg445_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg446_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg447_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg448_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg449_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg450_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg451_1 = rand_strided((80, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg452_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg453_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg454_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg455_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg456_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg457_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg458_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg459_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg460_1 = rand_strided((240, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg461_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg462_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg463_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg464_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg465_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg466_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg467_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg468_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg469_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg470_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg471_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg472_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg473_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg474_1 = rand_strided((60, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg475_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg476_1 = rand_strided((240, 60, 1, 1), (60, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg477_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg478_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg479_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg480_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg481_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg482_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg483_1 = rand_strided((80, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg484_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg485_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg486_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg487_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg488_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg489_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg490_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg491_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg492_1 = rand_strided((240, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg493_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg494_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg495_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg496_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg497_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg498_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg499_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg500_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg501_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg502_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg503_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg504_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg505_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg506_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg507_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg508_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg509_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg510_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg511_1 = rand_strided((80, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg512_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg513_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg514_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg515_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg516_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg517_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg518_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg519_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg520_1 = rand_strided((240, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg521_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg522_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg523_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg524_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg525_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg526_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg527_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg528_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg529_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg530_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg531_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg532_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg533_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg534_1 = rand_strided((60, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg535_1 = rand_strided((60, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg536_1 = rand_strided((240, 60, 1, 1), (60, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg537_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg538_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg539_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg540_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg541_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg542_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg543_1 = rand_strided((80, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg544_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg545_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg546_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg547_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg548_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg549_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg550_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg551_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg552_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg553_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg554_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg555_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg556_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg557_1 = rand_strided((1280, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg558_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg559_1 = rand_strided((1000, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    arg560_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1, arg358_1, arg359_1, arg360_1, arg361_1, arg362_1, arg363_1, arg364_1, arg365_1, arg366_1, arg367_1, arg368_1, arg369_1, arg370_1, arg371_1, arg372_1, arg373_1, arg374_1, arg375_1, arg376_1, arg377_1, arg378_1, arg379_1, arg380_1, arg381_1, arg382_1, arg383_1, arg384_1, arg385_1, arg386_1, arg387_1, arg388_1, arg389_1, arg390_1, arg391_1, arg392_1, arg393_1, arg394_1, arg395_1, arg396_1, arg397_1, arg398_1, arg399_1, arg400_1, arg401_1, arg402_1, arg403_1, arg404_1, arg405_1, arg406_1, arg407_1, arg408_1, arg409_1, arg410_1, arg411_1, arg412_1, arg413_1, arg414_1, arg415_1, arg416_1, arg417_1, arg418_1, arg419_1, arg420_1, arg421_1, arg422_1, arg423_1, arg424_1, arg425_1, arg426_1, arg427_1, arg428_1, arg429_1, arg430_1, arg431_1, arg432_1, arg433_1, arg434_1, arg435_1, arg436_1, arg437_1, arg438_1, arg439_1, arg440_1, arg441_1, arg442_1, arg443_1, arg444_1, arg445_1, arg446_1, arg447_1, arg448_1, arg449_1, arg450_1, arg451_1, arg452_1, arg453_1, arg454_1, arg455_1, arg456_1, arg457_1, arg458_1, arg459_1, arg460_1, arg461_1, arg462_1, arg463_1, arg464_1, arg465_1, arg466_1, arg467_1, arg468_1, arg469_1, arg470_1, arg471_1, arg472_1, arg473_1, arg474_1, arg475_1, arg476_1, arg477_1, arg478_1, arg479_1, arg480_1, arg481_1, arg482_1, arg483_1, arg484_1, arg485_1, arg486_1, arg487_1, arg488_1, arg489_1, arg490_1, arg491_1, arg492_1, arg493_1, arg494_1, arg495_1, arg496_1, arg497_1, arg498_1, arg499_1, arg500_1, arg501_1, arg502_1, arg503_1, arg504_1, arg505_1, arg506_1, arg507_1, arg508_1, arg509_1, arg510_1, arg511_1, arg512_1, arg513_1, arg514_1, arg515_1, arg516_1, arg517_1, arg518_1, arg519_1, arg520_1, arg521_1, arg522_1, arg523_1, arg524_1, arg525_1, arg526_1, arg527_1, arg528_1, arg529_1, arg530_1, arg531_1, arg532_1, arg533_1, arg534_1, arg535_1, arg536_1, arg537_1, arg538_1, arg539_1, arg540_1, arg541_1, arg542_1, arg543_1, arg544_1, arg545_1, arg546_1, arg547_1, arg548_1, arg549_1, arg550_1, arg551_1, arg552_1, arg553_1, arg554_1, arg555_1, arg556_1, arg557_1, arg558_1, arg559_1, arg560_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

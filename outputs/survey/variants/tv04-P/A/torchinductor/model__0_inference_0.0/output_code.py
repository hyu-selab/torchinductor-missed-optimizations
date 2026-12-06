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


# kernel path: /workspace/work/survey/cache/zx/czxffjg4prj7wyn5fa2jikyjhllmbgkx7r57zyntwfg4vvqkrh6k.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[32, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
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
    size_hints={'y': 128, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 6912, 'x': 3456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/mx/cmxdhkn3easqjfdmee2ie7ps4b44ngfsrwbkh6rhxs5txmz6u63z.py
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
triton_poi_fused__native_batch_norm_legit_no_training_relu_1 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ft/cftpgm6foqzvoxfr7jgbufzixrova25gtk4rm3ol6pj6qu5j5bc3.py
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
triton_poi_fused__native_batch_norm_legit_no_training_relu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7226112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/cy/ccygqow3hmkrju2p2jb4vyeeq2cigycn34itib2q2nzxyawjzp42.py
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
#   return %buf6
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_3', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 27648, 'x': 13824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_3(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/dj/cdj3ksikhawtexmdhnsoimd4gfsyklg4q3iymjhxjkzni2ijiddh.py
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
triton_poi_fused__native_batch_norm_legit_no_training_relu_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1807104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/s6/cs6kpxofzssqicueo75jfcajooe6l4ybfhkslh4lsrrvumtxvwpf.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %relu_2 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=relu_2]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   return %buf9
triton_red_fused_mean_5 = async_compile.triton('triton_red_fused_mean_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 611712, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_5(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/rv/crvwlcd7g26pra76diab2xugdcdj4ezehxsq4wn6rcnswvlzw4re.py
# Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale => mean
# Graph fragment:
#   %buf9 : Tensor "f32[1, 48, 1, 1, 25][1200, 1, 1200, 1200, 48]cuda:0" = PlaceHolder[target=buf9]
#   %buf10 : Tensor "f32[1, 48, 1, 1][48, 1, 48, 48]cuda:0" = PlaceHolder[target=buf10]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   return %buf10,%mean
triton_per_fused_mean_6 = async_compile.triton('triton_per_fused_mean_6', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 5184, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_6(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp5 = tl.full([1, 1], 3136.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/q3/cq3jt5z7lqqihquhbmvhulfmu773pkofy57nht2c766x6hfibc7e.py
# Topologically Sorted Source Nodes: [scale, scale_1, scale_2], Original ATen: [aten.mean, aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   scale => mean
#   scale_1 => convolution_4
#   scale_2 => relu_3
# Graph fragment:
#   %buf12 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=buf12]
#   %arg22_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   %convolution_4 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg21_1, %arg22_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_3 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_4,), kwargs = {})
#   return %relu_3
triton_poi_fused_convolution_mean_relu_7 = async_compile.triton('triton_poi_fused_convolution_mean_relu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_relu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 128}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_relu_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2g/c2gx5ifjiqkne6szh4ijfagmwckwbhq46byowgpcuh24rz7hdcg5.py
# Topologically Sorted Source Nodes: [scale, scale_1, scale_2, scale_3, scale_4, input_12], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_12 => mul_8
#   scale => mean
#   scale_1 => convolution_4
#   scale_2 => relu_3
#   scale_3 => convolution_5
#   scale_4 => sigmoid
# Graph fragment:
#   %buf14 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0" = PlaceHolder[target=buf14]
#   %arg24_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %relu_2 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=relu_2]
#   %mean : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_2, [-1, -2], True), kwargs = {})
#   %convolution_4 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg21_1, %arg22_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_3 : Tensor "f32[1, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_4,), kwargs = {})
#   %convolution_5 : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_3, %arg23_1, %arg24_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid : Tensor "f32[1, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_5,), kwargs = {})
#   %mul_8 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid, %relu_2), kwargs = {})
#   return %mul_8
triton_poi_fused_convolution_mean_mul_relu_sigmoid_8 = async_compile.triton('triton_poi_fused_convolution_mean_mul_relu_sigmoid_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_relu_sigmoid_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1806720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_relu_sigmoid_8(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/hm/chm43gp6fr4tzcrqrz4ic7mfkqrxjzzjrklv7rdfimsm74cff4kk.py
# Topologically Sorted Source Nodes: [input_5, input_14, x, input_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_14 => add_8, add_9, mul_10, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   input_15 => relu_4
#   input_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   x => add_10
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %convolution_6 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg26_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %add_10 : Tensor "f32[1, 48, 56, 56][150528, 1, 2688, 48]cuda:0" = PlaceHolder[target=add_10]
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
#   %unsqueeze_32 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg26_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_33), kwargs = {})
#   %add_8 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg28_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_9 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %unsqueeze_39), kwargs = {})
#   %add_10 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %add_9), kwargs = {})
#   %relu_4 : Tensor "f32[1, 48, 56, 56][150528, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_10,), kwargs = {})
#   return %add_10,%relu_4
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2409984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/qv/cqvtnbl63rugm5rxjhwffza2ohdamiqakritg3zhqcme3ltm67uh.py
# Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_19 => add_13, add_14, mul_13, mul_14, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_20 => relu_5
# Graph fragment:
#   %convolution_8 : Tensor "f32[1, 104, 56, 56][326144, 1, 5824, 104]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg36_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %arg39_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %unsqueeze_48 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg36_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_49), kwargs = {})
#   %add_13 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg37_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %unsqueeze_55), kwargs = {})
#   %relu_5 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_14,), kwargs = {})
#   return %relu_5
triton_poi_fused__native_batch_norm_legit_no_training_relu_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3915392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ns/cnsmozko7rymmjbzm72oppqdszo4p2gyfhr6hxgmoh4u4ihsydji.py
# Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_19 => add_13, add_14, mul_13, mul_14, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_20 => relu_5
#   input_21 => convolution_9
# Graph fragment:
#   %arg40_1 : Tensor "f32[104, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg40_1]
#   %unsqueeze_48 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg36_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_49), kwargs = {})
#   %add_13 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg37_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %unsqueeze_55), kwargs = {})
#   %relu_5 : Tensor "f32[1, 104, 56, 56][326144, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_14,), kwargs = {})
#   %convolution_9 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_5, %arg40_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 13), kwargs = {})
#   return %buf22
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 59904, 'x': 29952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/2d/c2dons4b6l5rn6ldr6c5ae2wpjbquc4yma7v3tkgn2nrdiog6z5q.py
# Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_22 => add_15, add_16, mul_15, mul_16, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   input_23 => relu_6
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg41_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %unsqueeze_56 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg41_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_57), kwargs = {})
#   %add_15 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_15, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_16 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_16, %unsqueeze_63), kwargs = {})
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_16,), kwargs = {})
#   return %relu_6
triton_poi_fused__native_batch_norm_legit_no_training_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 980096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/r5/cr5b2daffap5fz6nvlpjycuswb4jm6gpm4wuaih62kbrweinz72t.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_6]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf25
triton_red_fused_mean_13 = async_compile.triton('triton_red_fused_mean_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 331968, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_13(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/3z/c3zs2vfsmsk3geze7ns5jlbzapge6h4fx2jckdeqhjsz3xf3ygak.py
# Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_5 => mean_1
# Graph fragment:
#   %buf25 : Tensor "f32[1, 104, 1, 1, 7][728, 1, 728, 728, 104]cuda:0" = PlaceHolder[target=buf25]
#   %buf26 : Tensor "f32[1, 104, 1, 1][104, 1, 104, 104]cuda:0" = PlaceHolder[target=buf26]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   return %buf26,%mean_1
triton_per_fused_mean_14 = async_compile.triton('triton_per_fused_mean_14', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3744, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_14(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp5 = tl.full([1, 1], 784.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/eh/cehalh42qi53kjo3dbi5scy5c6itgglylydwiv5aq3rgjtzkdlb2.py
# Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7], Original ATen: [aten.mean, aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   scale_5 => mean_1
#   scale_6 => convolution_10
#   scale_7 => relu_7
# Graph fragment:
#   %buf28 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0" = PlaceHolder[target=buf28]
#   %arg46_1 : Tensor "f32[12][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   %convolution_10 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg45_1, %arg46_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_7 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_10,), kwargs = {})
#   return %relu_7
triton_poi_fused_convolution_mean_relu_15 = async_compile.triton('triton_poi_fused_convolution_mean_relu_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_relu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_relu_15(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/em/cemz6awcrm4ygkdh6tv34yxodczpb6aabgfitwqp6ye7scnyu6r2.py
# Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7, scale_8, scale_9, input_24], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_24 => mul_17
#   scale_5 => mean_1
#   scale_6 => convolution_10
#   scale_7 => relu_7
#   scale_8 => convolution_11
#   scale_9 => sigmoid_1
# Graph fragment:
#   %buf30 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0" = PlaceHolder[target=buf30]
#   %arg48_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %relu_6 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_6]
#   %mean_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_6, [-1, -2], True), kwargs = {})
#   %convolution_10 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg45_1, %arg46_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_7 : Tensor "f32[1, 12, 1, 1][12, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_10,), kwargs = {})
#   %convolution_11 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_7, %arg47_1, %arg48_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_1 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_11,), kwargs = {})
#   %mul_17 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_1, %relu_6), kwargs = {})
#   return %mul_17
triton_poi_fused_convolution_mean_mul_relu_sigmoid_16 = async_compile.triton('triton_poi_fused_convolution_mean_mul_relu_sigmoid_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_relu_sigmoid_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 979264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_relu_sigmoid_16(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/xf/cxf5o6azh3pvkkun4giesbn2dctgfafxf3siy3juv245po57spkz.py
# Topologically Sorted Source Nodes: [input_17, input_26, x_1, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_17 => add_11, add_12, mul_11, mul_12, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   input_26 => add_17, add_18, mul_18, mul_19, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_27 => relu_8
#   x_1 => add_19
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg31_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %arg32_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %convolution_12 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_12]
#   %arg50_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %arg53_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %add_19 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=add_19]
#   %unsqueeze_40 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg31_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_41), kwargs = {})
#   %add_11 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg32_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg33_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_12 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %unsqueeze_47), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg50_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_65), kwargs = {})
#   %add_17 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg51_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg52_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg53_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %unsqueeze_71), kwargs = {})
#   %add_19 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %add_18), kwargs = {})
#   %relu_8 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_19,), kwargs = {})
#   return %add_19,%relu_8
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1307904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/aq/caqzqbxk64lcsdkxasj56tks62qek7ogprp4embkfrkg27ukyzmz.py
# Topologically Sorted Source Nodes: [scale_10, scale_11, scale_12], Original ATen: [aten.mean, aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   scale_10 => mean_2
#   scale_11 => convolution_15
#   scale_12 => relu_11
# Graph fragment:
#   %buf43 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0" = PlaceHolder[target=buf43]
#   %arg65_1 : Tensor "f32[26][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %mean_2 : Tensor "f32[1, 104, 1, 1][104, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_10, [-1, -2], True), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_2, %arg64_1, %arg65_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_11 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_15,), kwargs = {})
#   return %relu_11
triton_poi_fused_convolution_mean_relu_18 = async_compile.triton('triton_poi_fused_convolution_mean_relu_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_relu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_relu_18(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 26
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ux/cuxxejmpqjxus36ndhwhs3m4vzskhizyuufs4btlr2jjxpiskfqf.py
# Topologically Sorted Source Nodes: [input_36, x_2, input_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_36 => add_24, add_25, mul_25, mul_26, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_37 => relu_12
#   x_2 => add_26
# Graph fragment:
#   %relu_8 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=relu_8]
#   %convolution_17 : Tensor "f32[1, 104, 28, 28][81536, 1, 2912, 104]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg69_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %arg72_1 : Tensor "f32[104][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %unsqueeze_88 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg69_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_17, %unsqueeze_89), kwargs = {})
#   %add_24 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg70_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[104][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_24,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg71_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[104, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[104, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_25 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %unsqueeze_95), kwargs = {})
#   %add_26 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_8, %add_25), kwargs = {})
#   %relu_12 : Tensor "f32[1, 104, 28, 28][81536, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_26,), kwargs = {})
#   return %relu_12
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1306240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/t3/ct3mf7xs65ozee7sxlhfnkmemd7r6ukkhueaki5e4dea2ye644d2.py
# Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_51 => add_36, add_37, mul_36, mul_37, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_52 => relu_17
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 208, 28, 28][163072, 1, 5824, 208]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg98_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %arg99_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %arg101_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg101_1]
#   %unsqueeze_128 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg98_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_129), kwargs = {})
#   %add_36 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg99_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %unsqueeze_135), kwargs = {})
#   %relu_17 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_37,), kwargs = {})
#   return %relu_17
triton_poi_fused__native_batch_norm_legit_no_training_relu_20 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1960192}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/4t/c4tflgpjcar4g6zkeevbmdfh7dxrd3u44tbs2gn6bulgidecnyk2.py
# Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_51 => add_36, add_37, mul_36, mul_37, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
#   input_52 => relu_17
#   input_53 => convolution_25
# Graph fragment:
#   %arg102_1 : Tensor "f32[208, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg102_1]
#   %unsqueeze_128 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg98_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_129), kwargs = {})
#   %add_36 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg99_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_36,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg100_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg101_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_37 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %unsqueeze_135), kwargs = {})
#   %relu_17 : Tensor "f32[1, 208, 28, 28][163072, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_37,), kwargs = {})
#   %convolution_25 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_17, %arg102_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 26), kwargs = {})
#   return %buf66
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 119808, 'x': 59904}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/pd/cpdxicuwbvi3fozpj6kf4eefu4n6zp26rixrhoxgxp3zi3qxyrhx.py
# Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_54 => add_38, add_39, mul_38, mul_39, rsqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
#   input_55 => relu_18
# Graph fragment:
#   %convolution_25 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg103_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %unsqueeze_136 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg103_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_17 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_137), kwargs = {})
#   %add_38 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_38,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_38 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_39 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_39 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_143), kwargs = {})
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_39,), kwargs = {})
#   return %relu_18
triton_poi_fused__native_batch_norm_legit_no_training_relu_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_22', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 492544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ii/cii664yu5meatitup3g2tieihcvcwtwgcge43houa2abpvb27eop.py
# Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_20 => mean_4
# Graph fragment:
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_18]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   return %buf69
triton_red_fused_mean_23 = async_compile.triton('triton_red_fused_mean_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_23', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 166400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_23(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/bq/cbqd2gmjhpv33t4ueble3jszaq34r2vsjyvabtwsuidpjhftlu24.py
# Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
# Source node to ATen node mapping:
#   scale_20 => mean_4
# Graph fragment:
#   %buf69 : Tensor "f32[1, 208, 1, 1, 2][416, 1, 416, 416, 208]cuda:0" = PlaceHolder[target=buf69]
#   %buf70 : Tensor "f32[1, 208, 1, 1][208, 1, 208, 208]cuda:0" = PlaceHolder[target=buf70]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   return %buf70,%mean_4
triton_per_fused_mean_24 = async_compile.triton('triton_per_fused_mean_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3328, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_24(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x0), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4u/c4udq3forcsmd6hz3scg6ilwqzpzebs6cw6cqlrovgmxh3emdwv2.py
# Topologically Sorted Source Nodes: [scale_20, scale_21, scale_22, scale_23, scale_24, input_56], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_56 => mul_40
#   scale_20 => mean_4
#   scale_21 => convolution_26
#   scale_22 => relu_19
#   scale_23 => convolution_27
#   scale_24 => sigmoid_4
# Graph fragment:
#   %buf74 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0" = PlaceHolder[target=buf74]
#   %arg110_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %relu_18 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_18]
#   %mean_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_18, [-1, -2], True), kwargs = {})
#   %convolution_26 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_4, %arg107_1, %arg108_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_19 : Tensor "f32[1, 26, 1, 1][26, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_26,), kwargs = {})
#   %convolution_27 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_19, %arg109_1, %arg110_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_4 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_27,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_4, %relu_18), kwargs = {})
#   return %mul_40
triton_poi_fused_convolution_mean_mul_relu_sigmoid_25 = async_compile.triton('triton_poi_fused_convolution_mean_mul_relu_sigmoid_25', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_relu_sigmoid_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 490880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_relu_sigmoid_25(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/2l/c2ldil7g5xo3nfo2md2o23fbz4mfqi3rzdex4p75zshj2jzry3d2.py
# Topologically Sorted Source Nodes: [input_49, input_58, x_4, input_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_49 => add_34, add_35, mul_34, mul_35, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
#   input_58 => add_40, add_41, mul_41, mul_42, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   input_59 => relu_20
#   x_4 => add_42
# Graph fragment:
#   %convolution_23 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_23]
#   %arg93_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %arg95_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %arg96_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %convolution_28 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_28]
#   %arg112_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %add_42 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=add_42]
#   %unsqueeze_120 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg93_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_23, %unsqueeze_121), kwargs = {})
#   %add_34 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg94_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_34 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg95_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_35 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_34, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg96_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_35 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_127), kwargs = {})
#   %unsqueeze_144 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_145), kwargs = {})
#   %add_40 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg113_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_42 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_41, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg115_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_41 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_42, %unsqueeze_151), kwargs = {})
#   %add_42 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_35, %add_41), kwargs = {})
#   %relu_20 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_42,), kwargs = {})
#   return %add_42,%relu_20
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 658944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/lc/clct3cwr5jynavbeczvgulf3k7abwcnksv3hzkctieamoectjl55.py
# Topologically Sorted Source Nodes: [scale_25, scale_26, scale_27], Original ATen: [aten.mean, aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   scale_25 => mean_5
#   scale_26 => convolution_31
#   scale_27 => relu_23
# Graph fragment:
#   %buf87 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0" = PlaceHolder[target=buf87]
#   %arg127_1 : Tensor "f32[52][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %mean_5 : Tensor "f32[1, 208, 1, 1][208, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_22, [-1, -2], True), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_5, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_23 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_31,), kwargs = {})
#   return %relu_23
triton_poi_fused_convolution_mean_relu_27 = async_compile.triton('triton_poi_fused_convolution_mean_relu_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 64}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_relu_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_relu_27(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 52
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/su/csu2ody2uqexjiyufkwg5q3yasnlhx56aa3o2u7f6zdmh752utlt.py
# Topologically Sorted Source Nodes: [input_68, x_5, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_68 => add_47, add_48, mul_48, mul_49, rsqrt_21, sub_21, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175
#   input_69 => relu_24
#   x_5 => add_49
# Graph fragment:
#   %relu_20 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=relu_20]
#   %convolution_33 : Tensor "f32[1, 208, 14, 14][40768, 1, 2912, 208]cuda:0" = PlaceHolder[target=convolution_33]
#   %arg131_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %arg132_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg132_1]
#   %arg133_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg133_1]
#   %arg134_1 : Tensor "f32[208][1]cuda:0" = PlaceHolder[target=arg134_1]
#   %unsqueeze_168 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, -1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, -1), kwargs = {})
#   %sub_21 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_33, %unsqueeze_169), kwargs = {})
#   %add_47 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg132_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[208][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_47,), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_48 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg133_1, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %mul_49 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %unsqueeze_173), kwargs = {})
#   %unsqueeze_174 : Tensor "f32[208, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg134_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[208, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %add_48 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %unsqueeze_175), kwargs = {})
#   %add_49 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_20, %add_48), kwargs = {})
#   %relu_24 : Tensor "f32[1, 208, 14, 14][40768, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_49,), kwargs = {})
#   return %relu_24
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 655616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/iw/ciwdekopptv7l3jzv3n3zniaehw5btvd7bcusxdfytbrxcsajghh.py
# Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_113 => add_80, add_81, mul_80, mul_81, rsqrt_35, sub_35, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287
#   input_114 => relu_41
# Graph fragment:
#   %convolution_55 : Tensor "f32[1, 440, 14, 14][86240, 1, 6160, 440]cuda:0" = PlaceHolder[target=convolution_55]
#   %arg217_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %arg220_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg220_1]
#   %unsqueeze_280 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_55, %unsqueeze_281), kwargs = {})
#   %add_80 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg218_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_285), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, -1), kwargs = {})
#   %add_81 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_287), kwargs = {})
#   %relu_41 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_81,), kwargs = {})
#   return %relu_41
triton_poi_fused__native_batch_norm_legit_no_training_relu_29 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1041920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ab/cabssogopetk3cibabq2yeryjx4i6ytclfki3fjkrxvwl3ojxq2a.py
# Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_113 => add_80, add_81, mul_80, mul_81, rsqrt_35, sub_35, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287
#   input_114 => relu_41
#   input_115 => convolution_56
# Graph fragment:
#   %arg221_1 : Tensor "f32[440, 8, 3, 3][72, 9, 3, 1]cuda:0" = PlaceHolder[target=arg221_1]
#   %unsqueeze_280 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_55, %unsqueeze_281), kwargs = {})
#   %add_80 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg218_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_285), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, -1), kwargs = {})
#   %add_81 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_287), kwargs = {})
#   %relu_41 : Tensor "f32[1, 440, 14, 14][86240, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_81,), kwargs = {})
#   %convolution_56 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_41, %arg221_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 55), kwargs = {})
#   return %buf152
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 253440, 'x': 126720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/iw/ciw75j4medeszps7b27aibxbk26xeabhq5jxisxgq4x3vacbnsne.py
# Topologically Sorted Source Nodes: [input_116, input_117, scale_50], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_116 => add_82, add_83, mul_82, mul_83, rsqrt_36, sub_36, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, unsqueeze_294, unsqueeze_295
#   input_117 => relu_42
#   scale_50 => mean_10
# Graph fragment:
#   %convolution_56 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_56]
#   %arg222_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg222_1]
#   %arg223_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %arg224_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg224_1]
#   %arg225_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_42]
#   %buf155 : Tensor "f32[1, 440, 1, 1][440, 1, 440, 440]cuda:0" = PlaceHolder[target=buf155]
#   %unsqueeze_288 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg222_1, -1), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, -1), kwargs = {})
#   %sub_36 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_56, %unsqueeze_289), kwargs = {})
#   %add_82 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg223_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_290, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_291), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg224_1, -1), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, -1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_293), kwargs = {})
#   %unsqueeze_294 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, -1), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_294, -1), kwargs = {})
#   %add_83 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_295), kwargs = {})
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   %mean_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_42, [-1, -2], True), kwargs = {})
#   return %relu_42,%buf155,%mean_10
triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 269280, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp18 = tl.full([1, 1], 49.0, tl.float32)
    tmp19 = (tmp17 / tmp18)
    tl.store(in_out_ptr0 + (x0 + 440*r0_1), tmp13, r0_mask & xmask)
    tl.store(in_out_ptr1 + (x0), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pa/cpajuxu5rqrmd6h2za2g7w57ueiyxoevmwxrrntxrdb5ge54w7le.py
# Topologically Sorted Source Nodes: [scale_50, scale_51, scale_52, scale_53, scale_54, input_118], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_118 => mul_84
#   scale_50 => mean_10
#   scale_51 => convolution_57
#   scale_52 => relu_43
#   scale_53 => convolution_58
#   scale_54 => sigmoid_10
# Graph fragment:
#   %buf159 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0" = PlaceHolder[target=buf159]
#   %arg229_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %relu_42 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_42]
#   %mean_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_42, [-1, -2], True), kwargs = {})
#   %convolution_57 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_10, %arg226_1, %arg227_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_43 : Tensor "f32[1, 52, 1, 1][52, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_57,), kwargs = {})
#   %convolution_58 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_43, %arg228_1, %arg229_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_10 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_58,), kwargs = {})
#   %mul_84 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_10, %relu_42), kwargs = {})
#   return %mul_84
triton_poi_fused_convolution_mean_mul_relu_sigmoid_32 = async_compile.triton('triton_poi_fused_convolution_mean_mul_relu_sigmoid_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_relu_sigmoid_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 262240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_relu_sigmoid_32(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ct/cctk2xbii5ieud52j644ve3qh4rynemxh7s4sbjyz7onpoaff5ef.py
# Topologically Sorted Source Nodes: [input_111, input_120, x_10, input_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_111 => add_78, add_79, mul_78, mul_79, rsqrt_34, sub_34, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279
#   input_120 => add_84, add_85, mul_85, mul_86, rsqrt_37, sub_37, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303
#   input_121 => relu_44
#   x_10 => add_86
# Graph fragment:
#   %convolution_54 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_54]
#   %arg212_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %arg213_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %arg214_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg214_1]
#   %arg215_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg215_1]
#   %convolution_59 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_59]
#   %arg231_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %arg232_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %arg233_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg233_1]
#   %arg234_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg234_1]
#   %add_86 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=add_86]
#   %unsqueeze_272 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %sub_34 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_54, %unsqueeze_273), kwargs = {})
#   %add_78 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg213_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_78,), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %unsqueeze_275), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg214_1, -1), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, -1), kwargs = {})
#   %mul_79 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_78, %unsqueeze_277), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg215_1, -1), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, -1), kwargs = {})
#   %add_79 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %unsqueeze_279), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg231_1, -1), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_59, %unsqueeze_297), kwargs = {})
#   %add_84 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg232_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_84,), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, -1), kwargs = {})
#   %mul_85 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_299), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg233_1, -1), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, -1), kwargs = {})
#   %mul_86 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_85, %unsqueeze_301), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg234_1, -1), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, -1), kwargs = {})
#   %add_85 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_86, %unsqueeze_303), kwargs = {})
#   %add_86 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_79, %add_85), kwargs = {})
#   %relu_44 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_86,), kwargs = {})
#   return %add_86,%relu_44
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 359040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/dy/cdy46rac4pjbzvbjczt4yy7oc5hhy5guusw2qgzusjb2l4mf25q6.py
# Topologically Sorted Source Nodes: [input_123, input_124], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_123 => add_87, add_88, mul_87, mul_88, rsqrt_38, sub_38, unsqueeze_304, unsqueeze_305, unsqueeze_306, unsqueeze_307, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311
#   input_124 => relu_45
# Graph fragment:
#   %convolution_60 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_60]
#   %arg236_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %arg237_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %arg238_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %arg239_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %unsqueeze_304 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg236_1, -1), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, -1), kwargs = {})
#   %sub_38 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_60, %unsqueeze_305), kwargs = {})
#   %add_87 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg237_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_87,), kwargs = {})
#   %unsqueeze_306 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_307 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_306, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_307), kwargs = {})
#   %unsqueeze_308 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, -1), kwargs = {})
#   %mul_88 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_87, %unsqueeze_309), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, -1), kwargs = {})
#   %add_88 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_88, %unsqueeze_311), kwargs = {})
#   %relu_45 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_88,), kwargs = {})
#   return %relu_45
triton_poi_fused__native_batch_norm_legit_no_training_relu_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 265760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/he/chepc6jhsq7oo6gbj6hcljhgadv7gxo6uymy3gvsojfexk2u5nsb.py
# Topologically Sorted Source Nodes: [scale_55, scale_56, scale_57], Original ATen: [aten.mean, aten.convolution, aten.relu]
# Source node to ATen node mapping:
#   scale_55 => mean_11
#   scale_56 => convolution_62
#   scale_57 => relu_47
# Graph fragment:
#   %buf171 : Tensor "f32[1, 110, 1, 1][110, 1, 1, 1]cuda:0" = PlaceHolder[target=buf171]
#   %arg246_1 : Tensor "f32[110][1]cuda:0" = PlaceHolder[target=arg246_1]
#   %mean_11 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_46, [-1, -2], True), kwargs = {})
#   %convolution_62 : Tensor "f32[1, 110, 1, 1][110, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_11, %arg245_1, %arg246_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %relu_47 : Tensor "f32[1, 110, 1, 1][110, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%convolution_62,), kwargs = {})
#   return %relu_47
triton_poi_fused_convolution_mean_relu_35 = async_compile.triton('triton_poi_fused_convolution_mean_relu_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 128}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_relu_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_relu_35(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 110
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yb/cybfa5h2aye55wlevaed7mv4cgsu7xxr3gtpc4myexrutovk3euc.py
# Topologically Sorted Source Nodes: [input_130, x_11, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_130 => add_91, add_92, mul_92, mul_93, rsqrt_40, sub_40, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323, unsqueeze_324, unsqueeze_325, unsqueeze_326, unsqueeze_327
#   input_131 => relu_48
#   x_11 => add_93
# Graph fragment:
#   %relu_44 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_44]
#   %convolution_64 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_64]
#   %arg250_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %arg251_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg251_1]
#   %arg252_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg252_1]
#   %arg253_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg253_1]
#   %unsqueeze_320 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg250_1, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_64, %unsqueeze_321), kwargs = {})
#   %add_91 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg251_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_91,), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %mul_92 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_323), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg252_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %mul_93 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_92, %unsqueeze_325), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg253_1, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %add_92 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_327), kwargs = {})
#   %add_93 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_44, %add_92), kwargs = {})
#   %relu_48 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_93,), kwargs = {})
#   return %relu_48
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 352000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/7h/c7hdl262z5ps2l2pueeidew3j3jnp424opo3w2juwp2yuj5a6obd.py
# Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_170 => add_119, add_120, mul_120, mul_121, rsqrt_52, sub_52, unsqueeze_416, unsqueeze_417, unsqueeze_418, unsqueeze_419, unsqueeze_420, unsqueeze_421, unsqueeze_422, unsqueeze_423
#   input_171 => relu_64
#   x_15 => add_121
#   x_16 => mean_16
# Graph fragment:
#   %relu_60 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=relu_60]
#   %convolution_84 : Tensor "f32[1, 440, 7, 7][21560, 1, 3080, 440]cuda:0" = PlaceHolder[target=convolution_84]
#   %arg326_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg326_1]
#   %arg327_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg327_1]
#   %arg328_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg328_1]
#   %arg329_1 : Tensor "f32[440][1]cuda:0" = PlaceHolder[target=arg329_1]
#   %buf228 : Tensor "f32[1, 440, 1, 1][440, 1, 440, 440]cuda:0" = PlaceHolder[target=buf228]
#   %unsqueeze_416 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg326_1, -1), kwargs = {})
#   %unsqueeze_417 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_416, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_84, %unsqueeze_417), kwargs = {})
#   %add_119 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg327_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[440][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_119,), kwargs = {})
#   %unsqueeze_418 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_419 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_418, -1), kwargs = {})
#   %mul_120 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_419), kwargs = {})
#   %unsqueeze_420 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg328_1, -1), kwargs = {})
#   %unsqueeze_421 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_420, -1), kwargs = {})
#   %mul_121 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_120, %unsqueeze_421), kwargs = {})
#   %unsqueeze_422 : Tensor "f32[440, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg329_1, -1), kwargs = {})
#   %unsqueeze_423 : Tensor "f32[440, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_422, -1), kwargs = {})
#   %add_120 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_121, %unsqueeze_423), kwargs = {})
#   %add_121 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_60, %add_120), kwargs = {})
#   %relu_64 : Tensor "f32[1, 440, 7, 7][21560, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_121,), kwargs = {})
#   %mean_16 : Tensor "f32[1, 440, 1, 1][440, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_64, [-1, -2], True), kwargs = {})
#   return %buf228,%mean_16
triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 183040, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
        assert_size_stride(arg0_1, (32, 3, 3, 3), (27, 9, 3, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((32, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg0_1, buf0, 96, 9, stream=raw_stream0)
            del arg0_1
            assert_size_stride(arg1_1, (1, 3, 224, 224), (3, 1, 672, 3), 'input')
            arg1_1 = copy_if_misaligned(arg1_1)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf1 = extern_kernels.convolution(arg1_1, buf0, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf1, (1, 32, 112, 112), (401408, 1, 3584, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg1_1
            del buf0
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf2 = buf1; del buf1  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_1.run(buf2, arg2_1, arg3_1, arg4_1, arg5_1, 401408, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (48, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf3 = extern_kernels.convolution(buf2, arg6_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf3, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride(arg11_1, (48, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.convolution]
            buf4 = extern_kernels.convolution(buf2, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf4, (1, 48, 112, 112), (602112, 1, 5376, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf2
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf5 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [input_7, input_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_2.run(buf5, arg12_1, arg13_1, arg14_1, arg15_1, 602112, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            assert_size_stride(arg16_1, (48, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf6 = empty_strided_cuda((48, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_3.run(arg16_1, buf6, 384, 9, stream=raw_stream0)
            del arg16_1
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf7 = extern_kernels.convolution(buf5, buf6, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=6, bias=None)
            assert_tensor_metadata(buf7, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf5
            del buf6
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_4.run(buf8, arg17_1, arg18_1, arg19_1, arg20_1, 150528, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            buf9 = empty_strided_cuda((1, 48, 1, 1, 25), (1200, 1, 1200, 1200, 48), torch.float32)
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_5.run(buf8, buf9, 1200, 126, stream=raw_stream0)
            buf10 = empty_strided_cuda((1, 48, 1, 1), (48, 1, 48, 48), torch.float32)
            buf11 = reinterpret_tensor(buf10, (1, 48, 1, 1), (48, 1, 1, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [scale], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_6.run(buf11, buf9, 48, 25, stream=raw_stream0)
            del buf9
            assert_size_stride(arg21_1, (8, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale, scale_1], Original ATen: [aten.mean, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 8, 1, 1), (8, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf11
            assert_size_stride(arg22_1, (8, ), (1, ), 'input')
            buf13 = buf12; del buf12  # reuse
            # Topologically Sorted Source Nodes: [scale, scale_1, scale_2], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_7.run(buf13, arg22_1, 8, stream=raw_stream0)
            del arg22_1
            assert_size_stride(arg23_1, (48, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale, scale_1, scale_2, scale_3], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf14 = extern_kernels.convolution(buf13, arg23_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (1, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg23_1
            del buf13
            assert_size_stride(arg24_1, (48, ), (1, ), 'input')
            buf15 = buf8; del buf8  # reuse
            # Topologically Sorted Source Nodes: [scale, scale_1, scale_2, scale_3, scale_4, input_12], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_8.run(buf15, buf14, arg24_1, 150528, stream=raw_stream0)
            del arg24_1
            del buf14
            assert_size_stride(arg25_1, (48, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale, scale_1, scale_2, scale_3, scale_4, input_12, input_13], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf16 = extern_kernels.convolution(buf15, arg25_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf16, (1, 48, 56, 56), (150528, 1, 2688, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            del buf15
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1, arg26_1, arg27_1, arg28_1, arg29_1), ((48, ), (48, ), (48, ), (48, ), (48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf3; del buf3  # reuse
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [input_5, input_14, x, input_15], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9.run(buf18, arg7_1, arg8_1, arg9_1, arg10_1, buf16, arg26_1, arg27_1, arg28_1, arg29_1, 150528, stream=raw_stream0)
            del arg10_1
            del arg26_1
            del arg27_1
            del arg28_1
            del arg29_1
            del arg7_1
            del arg8_1
            del arg9_1
            del buf16
            assert_size_stride(arg30_1, (104, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, input_16], Original ATen: [aten.relu, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg30_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf19, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg30_1
            assert_size_stride(arg35_1, (104, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten.convolution]
            buf20 = extern_kernels.convolution(buf18, arg35_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf20, (1, 104, 56, 56), (326144, 1, 5824, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg35_1
            del buf18
            assert_size_stride_grouped((arg36_1, arg37_1, arg38_1, arg39_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf21 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_10.run(buf21, arg36_1, arg37_1, arg38_1, arg39_1, 326144, stream=raw_stream0)
            del arg36_1
            del arg37_1
            del arg38_1
            del arg39_1
            assert_size_stride(arg40_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf22 = empty_strided_cuda((104, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg40_1, buf22, 832, 9, stream=raw_stream0)
            del arg40_1
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf23 = extern_kernels.convolution(buf21, buf22, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf23, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf21
            assert_size_stride_grouped((arg41_1, arg42_1, arg43_1, arg44_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf24 = buf23; del buf23  # reuse
            # Topologically Sorted Source Nodes: [input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf24, arg41_1, arg42_1, arg43_1, arg44_1, 81536, stream=raw_stream0)
            del arg41_1
            del arg42_1
            del arg43_1
            del arg44_1
            buf25 = empty_strided_cuda((1, 104, 1, 1, 7), (728, 1, 728, 728, 104), torch.float32)
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_13.run(buf24, buf25, 728, 112, stream=raw_stream0)
            buf26 = empty_strided_cuda((1, 104, 1, 1), (104, 1, 104, 104), torch.float32)
            buf27 = reinterpret_tensor(buf26, (1, 104, 1, 1), (104, 1, 1, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [scale_5], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_14.run(buf27, buf25, 104, 7, stream=raw_stream0)
            assert_size_stride(arg45_1, (12, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_5, scale_6], Original ATen: [aten.mean, aten.convolution]
            buf28 = extern_kernels.convolution(buf27, arg45_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf28, (1, 12, 1, 1), (12, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg45_1
            del buf27
            assert_size_stride(arg46_1, (12, ), (1, ), 'input')
            buf29 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_15.run(buf29, arg46_1, 12, stream=raw_stream0)
            del arg46_1
            assert_size_stride(arg47_1, (104, 12, 1, 1), (12, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7, scale_8], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf30 = extern_kernels.convolution(buf29, arg47_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf30, (1, 104, 1, 1), (104, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg47_1
            del buf29
            assert_size_stride(arg48_1, (104, ), (1, ), 'input')
            buf31 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7, scale_8, scale_9, input_24], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_16.run(buf31, buf30, arg48_1, 81536, stream=raw_stream0)
            del arg48_1
            assert_size_stride(arg49_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_5, scale_6, scale_7, scale_8, scale_9, input_24, input_25], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf32 = extern_kernels.convolution(buf31, arg49_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf32, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg49_1
            del buf31
            assert_size_stride_grouped((arg31_1, arg32_1, arg33_1, arg34_1, arg50_1, arg51_1, arg52_1, arg53_1), ((104, ), (104, ), (104, ), (104, ), (104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = buf19; del buf19  # reuse
            buf34 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [input_17, input_26, x_1, input_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_17.run(buf34, arg31_1, arg32_1, arg33_1, arg34_1, buf32, arg50_1, arg51_1, arg52_1, arg53_1, 81536, stream=raw_stream0)
            del arg31_1
            del arg32_1
            del arg33_1
            del arg34_1
            del arg50_1
            del arg51_1
            del arg52_1
            del arg53_1
            del buf32
            assert_size_stride(arg54_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.relu, aten.convolution]
            buf35 = extern_kernels.convolution(buf34, arg54_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg54_1
            assert_size_stride_grouped((arg55_1, arg56_1, arg57_1, arg58_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf36, arg55_1, arg56_1, arg57_1, arg58_1, 81536, stream=raw_stream0)
            del arg55_1
            del arg56_1
            del arg57_1
            del arg58_1
            assert_size_stride(arg59_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf37 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30, input_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg59_1, buf37, 832, 9, stream=raw_stream0)
            del arg59_1
            # Topologically Sorted Source Nodes: [input_29, input_30, input_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf38 = extern_kernels.convolution(buf36, buf37, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf38, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf36
            assert_size_stride_grouped((arg60_1, arg61_1, arg62_1, arg63_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [input_32, input_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf39, arg60_1, arg61_1, arg62_1, arg63_1, 81536, stream=raw_stream0)
            del arg60_1
            del arg61_1
            del arg62_1
            del arg63_1
            buf40 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_13.run(buf39, buf40, 728, 112, stream=raw_stream0)
            buf41 = reinterpret_tensor(buf30, (1, 104, 1, 1), (104, 1, 104, 104), 0); del buf30  # reuse
            buf42 = reinterpret_tensor(buf41, (1, 104, 1, 1), (104, 1, 1, 1), 0); del buf41  # reuse
            # Topologically Sorted Source Nodes: [scale_10], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_14.run(buf42, buf40, 104, 7, stream=raw_stream0)
            assert_size_stride(arg64_1, (26, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_10, scale_11], Original ATen: [aten.mean, aten.convolution]
            buf43 = extern_kernels.convolution(buf42, arg64_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf43, (1, 26, 1, 1), (26, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg64_1
            del buf42
            assert_size_stride(arg65_1, (26, ), (1, ), 'input')
            buf44 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [scale_10, scale_11, scale_12], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_18.run(buf44, arg65_1, 26, stream=raw_stream0)
            del arg65_1
            assert_size_stride(arg66_1, (104, 26, 1, 1), (26, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_10, scale_11, scale_12, scale_13], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf45 = extern_kernels.convolution(buf44, arg66_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 104, 1, 1), (104, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg66_1
            del buf44
            assert_size_stride(arg67_1, (104, ), (1, ), 'input')
            buf46 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [scale_10, scale_11, scale_12, scale_13, scale_14, input_34], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_16.run(buf46, buf45, arg67_1, 81536, stream=raw_stream0)
            del arg67_1
            assert_size_stride(arg68_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_10, scale_11, scale_12, scale_13, scale_14, input_34, input_35], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf47 = extern_kernels.convolution(buf46, arg68_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf47, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg68_1
            del buf46
            assert_size_stride_grouped((arg69_1, arg70_1, arg71_1, arg72_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [input_36, x_2, input_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf48, buf47, arg69_1, arg70_1, arg71_1, arg72_1, 81536, stream=raw_stream0)
            del arg69_1
            del arg70_1
            del arg71_1
            del arg72_1
            del buf47
            assert_size_stride(arg73_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten.convolution]
            buf49 = extern_kernels.convolution(buf48, arg73_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf49, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg73_1
            assert_size_stride_grouped((arg74_1, arg75_1, arg76_1, arg77_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf50 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf50, arg74_1, arg75_1, arg76_1, arg77_1, 81536, stream=raw_stream0)
            del arg74_1
            del arg75_1
            del arg76_1
            del arg77_1
            assert_size_stride(arg78_1, (104, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf51 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg78_1, buf51, 832, 9, stream=raw_stream0)
            del arg78_1
            # Topologically Sorted Source Nodes: [input_39, input_40, input_41], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf52 = extern_kernels.convolution(buf50, buf51, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=13, bias=None)
            assert_tensor_metadata(buf52, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del buf50
            del buf51
            assert_size_stride_grouped((arg79_1, arg80_1, arg81_1, arg82_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf53 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [input_42, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf53, arg79_1, arg80_1, arg81_1, arg82_1, 81536, stream=raw_stream0)
            del arg79_1
            del arg80_1
            del arg81_1
            del arg82_1
            buf54 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [scale_15], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_13.run(buf53, buf54, 728, 112, stream=raw_stream0)
            buf55 = reinterpret_tensor(buf45, (1, 104, 1, 1), (104, 1, 104, 104), 0); del buf45  # reuse
            buf56 = reinterpret_tensor(buf55, (1, 104, 1, 1), (104, 1, 1, 1), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [scale_15], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_14.run(buf56, buf54, 104, 7, stream=raw_stream0)
            del buf54
            assert_size_stride(arg83_1, (26, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_15, scale_16], Original ATen: [aten.mean, aten.convolution]
            buf57 = extern_kernels.convolution(buf56, arg83_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf57, (1, 26, 1, 1), (26, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg83_1
            del buf56
            assert_size_stride(arg84_1, (26, ), (1, ), 'input')
            buf58 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [scale_15, scale_16, scale_17], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_18.run(buf58, arg84_1, 26, stream=raw_stream0)
            del arg84_1
            assert_size_stride(arg85_1, (104, 26, 1, 1), (26, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_15, scale_16, scale_17, scale_18], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf59 = extern_kernels.convolution(buf58, arg85_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf59, (1, 104, 1, 1), (104, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg85_1
            del buf58
            assert_size_stride(arg86_1, (104, ), (1, ), 'input')
            buf60 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [scale_15, scale_16, scale_17, scale_18, scale_19, input_44], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_16.run(buf60, buf59, arg86_1, 81536, stream=raw_stream0)
            del arg86_1
            del buf59
            assert_size_stride(arg87_1, (104, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_15, scale_16, scale_17, scale_18, scale_19, input_44, input_45], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf61 = extern_kernels.convolution(buf60, arg87_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf61, (1, 104, 28, 28), (81536, 1, 2912, 104), torch.float32, 'torch.ops.aten.convolution.default')
            del arg87_1
            del buf60
            assert_size_stride_grouped((arg88_1, arg89_1, arg90_1, arg91_1), ((104, ), (104, ), (104, ), (104, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [input_46, x_3, input_47], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf62, buf61, arg88_1, arg89_1, arg90_1, arg91_1, 81536, stream=raw_stream0)
            del arg88_1
            del arg89_1
            del arg90_1
            del arg91_1
            del buf61
            assert_size_stride(arg92_1, (208, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48], Original ATen: [aten.convolution]
            buf63 = extern_kernels.convolution(buf62, arg92_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf63, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg92_1
            assert_size_stride(arg97_1, (208, 104, 1, 1), (104, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_50], Original ATen: [aten.convolution]
            buf64 = extern_kernels.convolution(buf62, arg97_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf64, (1, 208, 28, 28), (163072, 1, 5824, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg97_1
            del buf62
            assert_size_stride_grouped((arg98_1, arg99_1, arg100_1, arg101_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf65 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_20.run(buf65, arg98_1, arg99_1, arg100_1, arg101_1, 163072, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg102_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf66 = empty_strided_cuda((208, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg102_1, buf66, 1664, 9, stream=raw_stream0)
            del arg102_1
            # Topologically Sorted Source Nodes: [input_51, input_52, input_53], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf67 = extern_kernels.convolution(buf65, buf66, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf67, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf65
            assert_size_stride_grouped((arg103_1, arg104_1, arg105_1, arg106_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf68 = buf67; del buf67  # reuse
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf68, arg103_1, arg104_1, arg105_1, arg106_1, 40768, stream=raw_stream0)
            del arg103_1
            del arg104_1
            del arg105_1
            del arg106_1
            buf69 = empty_strided_cuda((1, 208, 1, 1, 2), (416, 1, 416, 416, 208), torch.float32)
            # Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf68, buf69, 416, 98, stream=raw_stream0)
            buf70 = empty_strided_cuda((1, 208, 1, 1), (208, 1, 208, 208), torch.float32)
            buf71 = reinterpret_tensor(buf70, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [scale_20], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf71, buf69, 208, 2, stream=raw_stream0)
            assert_size_stride(arg107_1, (26, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_20, scale_21], Original ATen: [aten.mean, aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg107_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf72, (1, 26, 1, 1), (26, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg107_1
            del buf71
            assert_size_stride(arg108_1, (26, ), (1, ), 'input')
            buf73 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [scale_20, scale_21, scale_22], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_18.run(buf73, arg108_1, 26, stream=raw_stream0)
            del arg108_1
            assert_size_stride(arg109_1, (208, 26, 1, 1), (26, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_20, scale_21, scale_22, scale_23], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf74 = extern_kernels.convolution(buf73, arg109_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf74, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg109_1
            del buf73
            assert_size_stride(arg110_1, (208, ), (1, ), 'input')
            buf75 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [scale_20, scale_21, scale_22, scale_23, scale_24, input_56], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf75, buf74, arg110_1, 40768, stream=raw_stream0)
            del arg110_1
            assert_size_stride(arg111_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_20, scale_21, scale_22, scale_23, scale_24, input_56, input_57], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf76 = extern_kernels.convolution(buf75, arg111_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf76, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg111_1
            del buf75
            assert_size_stride_grouped((arg93_1, arg94_1, arg95_1, arg96_1, arg112_1, arg113_1, arg114_1, arg115_1), ((208, ), (208, ), (208, ), (208, ), (208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf77 = buf63; del buf63  # reuse
            buf78 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_58, x_4, input_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_26.run(buf78, arg93_1, arg94_1, arg95_1, arg96_1, buf76, arg112_1, arg113_1, arg114_1, arg115_1, 40768, stream=raw_stream0)
            del arg112_1
            del arg113_1
            del arg114_1
            del arg115_1
            del arg93_1
            del arg94_1
            del arg95_1
            del arg96_1
            del buf76
            assert_size_stride(arg116_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_59, input_60], Original ATen: [aten.relu, aten.convolution]
            buf79 = extern_kernels.convolution(buf78, arg116_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg116_1
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1, arg120_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf80 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [input_61, input_62], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf80, arg117_1, arg118_1, arg119_1, arg120_1, 40768, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            del arg120_1
            assert_size_stride(arg121_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf81 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [input_61, input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg121_1, buf81, 1664, 9, stream=raw_stream0)
            del arg121_1
            # Topologically Sorted Source Nodes: [input_61, input_62, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf82 = extern_kernels.convolution(buf80, buf81, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf82, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf80
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1, arg125_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf83 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [input_64, input_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf83, arg122_1, arg123_1, arg124_1, arg125_1, 40768, stream=raw_stream0)
            del arg122_1
            del arg123_1
            del arg124_1
            del arg125_1
            buf84 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [scale_25], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf83, buf84, 416, 98, stream=raw_stream0)
            buf85 = reinterpret_tensor(buf74, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf74  # reuse
            buf86 = reinterpret_tensor(buf85, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [scale_25], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf86, buf84, 208, 2, stream=raw_stream0)
            assert_size_stride(arg126_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_25, scale_26], Original ATen: [aten.mean, aten.convolution]
            buf87 = extern_kernels.convolution(buf86, arg126_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf87, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg126_1
            del buf86
            assert_size_stride(arg127_1, (52, ), (1, ), 'input')
            buf88 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [scale_25, scale_26, scale_27], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf88, arg127_1, 52, stream=raw_stream0)
            del arg127_1
            assert_size_stride(arg128_1, (208, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_25, scale_26, scale_27, scale_28], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf89 = extern_kernels.convolution(buf88, arg128_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf89, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg128_1
            del buf88
            assert_size_stride(arg129_1, (208, ), (1, ), 'input')
            buf90 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [scale_25, scale_26, scale_27, scale_28, scale_29, input_66], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf90, buf89, arg129_1, 40768, stream=raw_stream0)
            del arg129_1
            assert_size_stride(arg130_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_25, scale_26, scale_27, scale_28, scale_29, input_66, input_67], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf91 = extern_kernels.convolution(buf90, arg130_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf91, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg130_1
            del buf90
            assert_size_stride_grouped((arg131_1, arg132_1, arg133_1, arg134_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf92 = buf78; del buf78  # reuse
            # Topologically Sorted Source Nodes: [input_68, x_5, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28.run(buf92, buf91, arg131_1, arg132_1, arg133_1, arg134_1, 40768, stream=raw_stream0)
            del arg131_1
            del arg132_1
            del arg133_1
            del arg134_1
            del buf91
            assert_size_stride(arg135_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_70], Original ATen: [aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg135_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg135_1
            assert_size_stride_grouped((arg136_1, arg137_1, arg138_1, arg139_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf94, arg136_1, arg137_1, arg138_1, arg139_1, 40768, stream=raw_stream0)
            del arg136_1
            del arg137_1
            del arg138_1
            del arg139_1
            assert_size_stride(arg140_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf95 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_71, input_72, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg140_1, buf95, 1664, 9, stream=raw_stream0)
            del arg140_1
            # Topologically Sorted Source Nodes: [input_71, input_72, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf96 = extern_kernels.convolution(buf94, buf95, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf96, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf94
            assert_size_stride_grouped((arg141_1, arg142_1, arg143_1, arg144_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf97 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf97, arg141_1, arg142_1, arg143_1, arg144_1, 40768, stream=raw_stream0)
            del arg141_1
            del arg142_1
            del arg143_1
            del arg144_1
            buf98 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [scale_30], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf97, buf98, 416, 98, stream=raw_stream0)
            buf99 = reinterpret_tensor(buf89, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf89  # reuse
            buf100 = reinterpret_tensor(buf99, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [scale_30], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf100, buf98, 208, 2, stream=raw_stream0)
            assert_size_stride(arg145_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_30, scale_31], Original ATen: [aten.mean, aten.convolution]
            buf101 = extern_kernels.convolution(buf100, arg145_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf101, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg145_1
            del buf100
            assert_size_stride(arg146_1, (52, ), (1, ), 'input')
            buf102 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [scale_30, scale_31, scale_32], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf102, arg146_1, 52, stream=raw_stream0)
            del arg146_1
            assert_size_stride(arg147_1, (208, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_30, scale_31, scale_32, scale_33], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf103 = extern_kernels.convolution(buf102, arg147_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf103, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg147_1
            del buf102
            assert_size_stride(arg148_1, (208, ), (1, ), 'input')
            buf104 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [scale_30, scale_31, scale_32, scale_33, scale_34, input_76], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf104, buf103, arg148_1, 40768, stream=raw_stream0)
            del arg148_1
            assert_size_stride(arg149_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_30, scale_31, scale_32, scale_33, scale_34, input_76, input_77], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf105 = extern_kernels.convolution(buf104, arg149_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg149_1
            del buf104
            assert_size_stride_grouped((arg150_1, arg151_1, arg152_1, arg153_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf106 = buf92; del buf92  # reuse
            # Topologically Sorted Source Nodes: [input_78, x_6, input_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28.run(buf106, buf105, arg150_1, arg151_1, arg152_1, arg153_1, 40768, stream=raw_stream0)
            del arg150_1
            del arg151_1
            del arg152_1
            del arg153_1
            del buf105
            assert_size_stride(arg154_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_80], Original ATen: [aten.convolution]
            buf107 = extern_kernels.convolution(buf106, arg154_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg154_1
            assert_size_stride_grouped((arg155_1, arg156_1, arg157_1, arg158_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf108 = buf107; del buf107  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf108, arg155_1, arg156_1, arg157_1, arg158_1, 40768, stream=raw_stream0)
            del arg155_1
            del arg156_1
            del arg157_1
            del arg158_1
            assert_size_stride(arg159_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf109 = buf95; del buf95  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg159_1, buf109, 1664, 9, stream=raw_stream0)
            del arg159_1
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf110 = extern_kernels.convolution(buf108, buf109, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf110, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf108
            assert_size_stride_grouped((arg160_1, arg161_1, arg162_1, arg163_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf111 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [input_84, input_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf111, arg160_1, arg161_1, arg162_1, arg163_1, 40768, stream=raw_stream0)
            del arg160_1
            del arg161_1
            del arg162_1
            del arg163_1
            buf112 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [scale_35], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf111, buf112, 416, 98, stream=raw_stream0)
            buf113 = reinterpret_tensor(buf103, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf103  # reuse
            buf114 = reinterpret_tensor(buf113, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [scale_35], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf114, buf112, 208, 2, stream=raw_stream0)
            assert_size_stride(arg164_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_35, scale_36], Original ATen: [aten.mean, aten.convolution]
            buf115 = extern_kernels.convolution(buf114, arg164_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf115, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg164_1
            del buf114
            assert_size_stride(arg165_1, (52, ), (1, ), 'input')
            buf116 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [scale_35, scale_36, scale_37], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf116, arg165_1, 52, stream=raw_stream0)
            del arg165_1
            assert_size_stride(arg166_1, (208, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_35, scale_36, scale_37, scale_38], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf117 = extern_kernels.convolution(buf116, arg166_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf117, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg166_1
            del buf116
            assert_size_stride(arg167_1, (208, ), (1, ), 'input')
            buf118 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [scale_35, scale_36, scale_37, scale_38, scale_39, input_86], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf118, buf117, arg167_1, 40768, stream=raw_stream0)
            del arg167_1
            assert_size_stride(arg168_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_35, scale_36, scale_37, scale_38, scale_39, input_86, input_87], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf119 = extern_kernels.convolution(buf118, arg168_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf119, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg168_1
            del buf118
            assert_size_stride_grouped((arg169_1, arg170_1, arg171_1, arg172_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf120 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [input_88, x_7, input_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28.run(buf120, buf119, arg169_1, arg170_1, arg171_1, arg172_1, 40768, stream=raw_stream0)
            del arg169_1
            del arg170_1
            del arg171_1
            del arg172_1
            del buf119
            assert_size_stride(arg173_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_90], Original ATen: [aten.convolution]
            buf121 = extern_kernels.convolution(buf120, arg173_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf121, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg173_1
            assert_size_stride_grouped((arg174_1, arg175_1, arg176_1, arg177_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf122 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf122, arg174_1, arg175_1, arg176_1, arg177_1, 40768, stream=raw_stream0)
            del arg174_1
            del arg175_1
            del arg176_1
            del arg177_1
            assert_size_stride(arg178_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf123 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg178_1, buf123, 1664, 9, stream=raw_stream0)
            del arg178_1
            # Topologically Sorted Source Nodes: [input_91, input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf124 = extern_kernels.convolution(buf122, buf123, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf124, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf122
            assert_size_stride_grouped((arg179_1, arg180_1, arg181_1, arg182_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf125 = buf124; del buf124  # reuse
            # Topologically Sorted Source Nodes: [input_94, input_95], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf125, arg179_1, arg180_1, arg181_1, arg182_1, 40768, stream=raw_stream0)
            del arg179_1
            del arg180_1
            del arg181_1
            del arg182_1
            buf126 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [scale_40], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf125, buf126, 416, 98, stream=raw_stream0)
            buf127 = reinterpret_tensor(buf117, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf117  # reuse
            buf128 = reinterpret_tensor(buf127, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [scale_40], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf128, buf126, 208, 2, stream=raw_stream0)
            assert_size_stride(arg183_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_40, scale_41], Original ATen: [aten.mean, aten.convolution]
            buf129 = extern_kernels.convolution(buf128, arg183_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf129, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg183_1
            del buf128
            assert_size_stride(arg184_1, (52, ), (1, ), 'input')
            buf130 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [scale_40, scale_41, scale_42], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf130, arg184_1, 52, stream=raw_stream0)
            del arg184_1
            assert_size_stride(arg185_1, (208, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_40, scale_41, scale_42, scale_43], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf131 = extern_kernels.convolution(buf130, arg185_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf131, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg185_1
            del buf130
            assert_size_stride(arg186_1, (208, ), (1, ), 'input')
            buf132 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [scale_40, scale_41, scale_42, scale_43, scale_44, input_96], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf132, buf131, arg186_1, 40768, stream=raw_stream0)
            del arg186_1
            assert_size_stride(arg187_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_40, scale_41, scale_42, scale_43, scale_44, input_96, input_97], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf133 = extern_kernels.convolution(buf132, arg187_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf133, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg187_1
            del buf132
            assert_size_stride_grouped((arg188_1, arg189_1, arg190_1, arg191_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf134 = buf120; del buf120  # reuse
            # Topologically Sorted Source Nodes: [input_98, x_8, input_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28.run(buf134, buf133, arg188_1, arg189_1, arg190_1, arg191_1, 40768, stream=raw_stream0)
            del arg188_1
            del arg189_1
            del arg190_1
            del arg191_1
            del buf133
            assert_size_stride(arg192_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_100], Original ATen: [aten.convolution]
            buf135 = extern_kernels.convolution(buf134, arg192_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf135, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg192_1
            assert_size_stride_grouped((arg193_1, arg194_1, arg195_1, arg196_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf136 = buf135; del buf135  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_102], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf136, arg193_1, arg194_1, arg195_1, arg196_1, 40768, stream=raw_stream0)
            del arg193_1
            del arg194_1
            del arg195_1
            del arg196_1
            assert_size_stride(arg197_1, (208, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf137 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_102, input_103], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_21.run(arg197_1, buf137, 1664, 9, stream=raw_stream0)
            del arg197_1
            # Topologically Sorted Source Nodes: [input_101, input_102, input_103], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf138 = extern_kernels.convolution(buf136, buf137, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=26, bias=None)
            assert_tensor_metadata(buf138, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del buf136
            del buf137
            assert_size_stride_grouped((arg198_1, arg199_1, arg200_1, arg201_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf139 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_22.run(buf139, arg198_1, arg199_1, arg200_1, arg201_1, 40768, stream=raw_stream0)
            del arg198_1
            del arg199_1
            del arg200_1
            del arg201_1
            buf140 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [scale_45], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_23.run(buf139, buf140, 416, 98, stream=raw_stream0)
            buf141 = reinterpret_tensor(buf131, (1, 208, 1, 1), (208, 1, 208, 208), 0); del buf131  # reuse
            buf142 = reinterpret_tensor(buf141, (1, 208, 1, 1), (208, 1, 1, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [scale_45], Original ATen: [aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_24.run(buf142, buf140, 208, 2, stream=raw_stream0)
            del buf140
            assert_size_stride(arg202_1, (52, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_45, scale_46], Original ATen: [aten.mean, aten.convolution]
            buf143 = extern_kernels.convolution(buf142, arg202_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf143, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg202_1
            del buf142
            assert_size_stride(arg203_1, (52, ), (1, ), 'input')
            buf144 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [scale_45, scale_46, scale_47], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf144, arg203_1, 52, stream=raw_stream0)
            del arg203_1
            assert_size_stride(arg204_1, (208, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_45, scale_46, scale_47, scale_48], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf145 = extern_kernels.convolution(buf144, arg204_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf145, (1, 208, 1, 1), (208, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg204_1
            del buf144
            assert_size_stride(arg205_1, (208, ), (1, ), 'input')
            buf146 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [scale_45, scale_46, scale_47, scale_48, scale_49, input_106], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_25.run(buf146, buf145, arg205_1, 40768, stream=raw_stream0)
            del arg205_1
            del buf145
            assert_size_stride(arg206_1, (208, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_45, scale_46, scale_47, scale_48, scale_49, input_106, input_107], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf147 = extern_kernels.convolution(buf146, arg206_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf147, (1, 208, 14, 14), (40768, 1, 2912, 208), torch.float32, 'torch.ops.aten.convolution.default')
            del arg206_1
            del buf146
            assert_size_stride_grouped((arg207_1, arg208_1, arg209_1, arg210_1), ((208, ), (208, ), (208, ), (208, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf148 = buf134; del buf134  # reuse
            # Topologically Sorted Source Nodes: [input_108, x_9, input_109], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_28.run(buf148, buf147, arg207_1, arg208_1, arg209_1, arg210_1, 40768, stream=raw_stream0)
            del arg207_1
            del arg208_1
            del arg209_1
            del arg210_1
            del buf147
            assert_size_stride(arg211_1, (440, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten.convolution]
            buf149 = extern_kernels.convolution(buf148, arg211_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf149, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg211_1
            assert_size_stride(arg216_1, (440, 208, 1, 1), (208, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_112], Original ATen: [aten.convolution]
            buf150 = extern_kernels.convolution(buf148, arg216_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf150, (1, 440, 14, 14), (86240, 1, 6160, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg216_1
            del buf148
            assert_size_stride_grouped((arg217_1, arg218_1, arg219_1, arg220_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf151 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_29.run(buf151, arg217_1, arg218_1, arg219_1, arg220_1, 86240, stream=raw_stream0)
            del arg217_1
            del arg218_1
            del arg219_1
            del arg220_1
            assert_size_stride(arg221_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf152 = empty_strided_cuda((440, 8, 3, 3), (72, 1, 24, 8), torch.float32)
            # Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg221_1, buf152, 3520, 9, stream=raw_stream0)
            del arg221_1
            # Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf153 = extern_kernels.convolution(buf151, buf152, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf153, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf151
            assert_size_stride_grouped((arg222_1, arg223_1, arg224_1, arg225_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf154 = buf153; del buf153  # reuse
            buf155 = empty_strided_cuda((1, 440, 1, 1), (440, 1, 440, 440), torch.float32)
            buf156 = reinterpret_tensor(buf155, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [input_116, input_117, scale_50], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf154, buf156, arg222_1, arg223_1, arg224_1, arg225_1, 440, 49, stream=raw_stream0)
            del arg222_1
            del arg223_1
            del arg224_1
            del arg225_1
            assert_size_stride(arg226_1, (52, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_50, scale_51], Original ATen: [aten.mean, aten.convolution]
            buf157 = extern_kernels.convolution(buf156, arg226_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf157, (1, 52, 1, 1), (52, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg226_1
            del buf156
            assert_size_stride(arg227_1, (52, ), (1, ), 'input')
            buf158 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [scale_50, scale_51, scale_52], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_27.run(buf158, arg227_1, 52, stream=raw_stream0)
            del arg227_1
            assert_size_stride(arg228_1, (440, 52, 1, 1), (52, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_50, scale_51, scale_52, scale_53], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf159 = extern_kernels.convolution(buf158, arg228_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf159, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg228_1
            del buf158
            assert_size_stride(arg229_1, (440, ), (1, ), 'input')
            buf160 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [scale_50, scale_51, scale_52, scale_53, scale_54, input_118], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf160, buf159, arg229_1, 21560, stream=raw_stream0)
            del arg229_1
            assert_size_stride(arg230_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_50, scale_51, scale_52, scale_53, scale_54, input_118, input_119], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf161 = extern_kernels.convolution(buf160, arg230_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf161, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg230_1
            del buf160
            assert_size_stride_grouped((arg212_1, arg213_1, arg214_1, arg215_1, arg231_1, arg232_1, arg233_1, arg234_1), ((440, ), (440, ), (440, ), (440, ), (440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf162 = buf149; del buf149  # reuse
            buf163 = buf162; del buf162  # reuse
            # Topologically Sorted Source Nodes: [input_111, input_120, x_10, input_121], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_33.run(buf163, arg212_1, arg213_1, arg214_1, arg215_1, buf161, arg231_1, arg232_1, arg233_1, arg234_1, 21560, stream=raw_stream0)
            del arg212_1
            del arg213_1
            del arg214_1
            del arg215_1
            del arg231_1
            del arg232_1
            del arg233_1
            del arg234_1
            del buf161
            assert_size_stride(arg235_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_121, input_122], Original ATen: [aten.relu, aten.convolution]
            buf164 = extern_kernels.convolution(buf163, arg235_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf164, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg235_1
            assert_size_stride_grouped((arg236_1, arg237_1, arg238_1, arg239_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf165 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_123, input_124], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_34.run(buf165, arg236_1, arg237_1, arg238_1, arg239_1, 21560, stream=raw_stream0)
            del arg236_1
            del arg237_1
            del arg238_1
            del arg239_1
            assert_size_stride(arg240_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf166 = buf152; del buf152  # reuse
            # Topologically Sorted Source Nodes: [input_123, input_124, input_125], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg240_1, buf166, 3520, 9, stream=raw_stream0)
            del arg240_1
            # Topologically Sorted Source Nodes: [input_123, input_124, input_125], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf167 = extern_kernels.convolution(buf165, buf166, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf167, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf165
            assert_size_stride_grouped((arg241_1, arg242_1, arg243_1, arg244_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf168 = buf167; del buf167  # reuse
            buf169 = reinterpret_tensor(buf159, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf159  # reuse
            buf170 = reinterpret_tensor(buf169, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf169  # reuse
            # Topologically Sorted Source Nodes: [input_126, input_127, scale_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf168, buf170, arg241_1, arg242_1, arg243_1, arg244_1, 440, 49, stream=raw_stream0)
            del arg241_1
            del arg242_1
            del arg243_1
            del arg244_1
            assert_size_stride(arg245_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_55, scale_56], Original ATen: [aten.mean, aten.convolution]
            buf171 = extern_kernels.convolution(buf170, arg245_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf171, (1, 110, 1, 1), (110, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg245_1
            del buf170
            assert_size_stride(arg246_1, (110, ), (1, ), 'input')
            buf172 = buf171; del buf171  # reuse
            # Topologically Sorted Source Nodes: [scale_55, scale_56, scale_57], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_35.run(buf172, arg246_1, 110, stream=raw_stream0)
            del arg246_1
            assert_size_stride(arg247_1, (440, 110, 1, 1), (110, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_55, scale_56, scale_57, scale_58], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf173 = extern_kernels.convolution(buf172, arg247_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf173, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg247_1
            del buf172
            assert_size_stride(arg248_1, (440, ), (1, ), 'input')
            buf174 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [scale_55, scale_56, scale_57, scale_58, scale_59, input_128], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf174, buf173, arg248_1, 21560, stream=raw_stream0)
            del arg248_1
            assert_size_stride(arg249_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_55, scale_56, scale_57, scale_58, scale_59, input_128, input_129], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf175 = extern_kernels.convolution(buf174, arg249_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf175, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg249_1
            del buf174
            assert_size_stride_grouped((arg250_1, arg251_1, arg252_1, arg253_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf176 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_130, x_11, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36.run(buf176, buf175, arg250_1, arg251_1, arg252_1, arg253_1, 21560, stream=raw_stream0)
            del arg250_1
            del arg251_1
            del arg252_1
            del arg253_1
            del buf175
            assert_size_stride(arg254_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132], Original ATen: [aten.convolution]
            buf177 = extern_kernels.convolution(buf176, arg254_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf177, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg254_1
            assert_size_stride_grouped((arg255_1, arg256_1, arg257_1, arg258_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf178 = buf177; del buf177  # reuse
            # Topologically Sorted Source Nodes: [input_133, input_134], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_34.run(buf178, arg255_1, arg256_1, arg257_1, arg258_1, 21560, stream=raw_stream0)
            del arg255_1
            del arg256_1
            del arg257_1
            del arg258_1
            assert_size_stride(arg259_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf179 = buf166; del buf166  # reuse
            # Topologically Sorted Source Nodes: [input_133, input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg259_1, buf179, 3520, 9, stream=raw_stream0)
            del arg259_1
            # Topologically Sorted Source Nodes: [input_133, input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf180 = extern_kernels.convolution(buf178, buf179, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf180, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf178
            assert_size_stride_grouped((arg260_1, arg261_1, arg262_1, arg263_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf181 = buf180; del buf180  # reuse
            buf182 = reinterpret_tensor(buf173, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf173  # reuse
            buf183 = reinterpret_tensor(buf182, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [input_136, input_137, scale_60], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf181, buf183, arg260_1, arg261_1, arg262_1, arg263_1, 440, 49, stream=raw_stream0)
            del arg260_1
            del arg261_1
            del arg262_1
            del arg263_1
            assert_size_stride(arg264_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_60, scale_61], Original ATen: [aten.mean, aten.convolution]
            buf184 = extern_kernels.convolution(buf183, arg264_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf184, (1, 110, 1, 1), (110, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg264_1
            del buf183
            assert_size_stride(arg265_1, (110, ), (1, ), 'input')
            buf185 = buf184; del buf184  # reuse
            # Topologically Sorted Source Nodes: [scale_60, scale_61, scale_62], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_35.run(buf185, arg265_1, 110, stream=raw_stream0)
            del arg265_1
            assert_size_stride(arg266_1, (440, 110, 1, 1), (110, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_60, scale_61, scale_62, scale_63], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf186 = extern_kernels.convolution(buf185, arg266_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf186, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg266_1
            del buf185
            assert_size_stride(arg267_1, (440, ), (1, ), 'input')
            buf187 = buf181; del buf181  # reuse
            # Topologically Sorted Source Nodes: [scale_60, scale_61, scale_62, scale_63, scale_64, input_138], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf187, buf186, arg267_1, 21560, stream=raw_stream0)
            del arg267_1
            assert_size_stride(arg268_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_60, scale_61, scale_62, scale_63, scale_64, input_138, input_139], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf188 = extern_kernels.convolution(buf187, arg268_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf188, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg268_1
            del buf187
            assert_size_stride_grouped((arg269_1, arg270_1, arg271_1, arg272_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf189 = buf176; del buf176  # reuse
            # Topologically Sorted Source Nodes: [input_140, x_12, input_141], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36.run(buf189, buf188, arg269_1, arg270_1, arg271_1, arg272_1, 21560, stream=raw_stream0)
            del arg269_1
            del arg270_1
            del arg271_1
            del arg272_1
            del buf188
            assert_size_stride(arg273_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_142], Original ATen: [aten.convolution]
            buf190 = extern_kernels.convolution(buf189, arg273_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf190, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg273_1
            assert_size_stride_grouped((arg274_1, arg275_1, arg276_1, arg277_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf191 = buf190; del buf190  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_34.run(buf191, arg274_1, arg275_1, arg276_1, arg277_1, 21560, stream=raw_stream0)
            del arg274_1
            del arg275_1
            del arg276_1
            del arg277_1
            assert_size_stride(arg278_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf192 = buf179; del buf179  # reuse
            # Topologically Sorted Source Nodes: [input_143, input_144, input_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg278_1, buf192, 3520, 9, stream=raw_stream0)
            del arg278_1
            # Topologically Sorted Source Nodes: [input_143, input_144, input_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf193 = extern_kernels.convolution(buf191, buf192, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf193, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf191
            assert_size_stride_grouped((arg279_1, arg280_1, arg281_1, arg282_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf194 = buf193; del buf193  # reuse
            buf195 = reinterpret_tensor(buf186, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf186  # reuse
            buf196 = reinterpret_tensor(buf195, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf195  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147, scale_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf194, buf196, arg279_1, arg280_1, arg281_1, arg282_1, 440, 49, stream=raw_stream0)
            del arg279_1
            del arg280_1
            del arg281_1
            del arg282_1
            assert_size_stride(arg283_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_65, scale_66], Original ATen: [aten.mean, aten.convolution]
            buf197 = extern_kernels.convolution(buf196, arg283_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf197, (1, 110, 1, 1), (110, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg283_1
            del buf196
            assert_size_stride(arg284_1, (110, ), (1, ), 'input')
            buf198 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [scale_65, scale_66, scale_67], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_35.run(buf198, arg284_1, 110, stream=raw_stream0)
            del arg284_1
            assert_size_stride(arg285_1, (440, 110, 1, 1), (110, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_65, scale_66, scale_67, scale_68], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf199 = extern_kernels.convolution(buf198, arg285_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf199, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg285_1
            del buf198
            assert_size_stride(arg286_1, (440, ), (1, ), 'input')
            buf200 = buf194; del buf194  # reuse
            # Topologically Sorted Source Nodes: [scale_65, scale_66, scale_67, scale_68, scale_69, input_148], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf200, buf199, arg286_1, 21560, stream=raw_stream0)
            del arg286_1
            assert_size_stride(arg287_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_65, scale_66, scale_67, scale_68, scale_69, input_148, input_149], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf201 = extern_kernels.convolution(buf200, arg287_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf201, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg287_1
            del buf200
            assert_size_stride_grouped((arg288_1, arg289_1, arg290_1, arg291_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf202 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_150, x_13, input_151], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36.run(buf202, buf201, arg288_1, arg289_1, arg290_1, arg291_1, 21560, stream=raw_stream0)
            del arg288_1
            del arg289_1
            del arg290_1
            del arg291_1
            del buf201
            assert_size_stride(arg292_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_152], Original ATen: [aten.convolution]
            buf203 = extern_kernels.convolution(buf202, arg292_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf203, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg292_1
            assert_size_stride_grouped((arg293_1, arg294_1, arg295_1, arg296_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf204 = buf203; del buf203  # reuse
            # Topologically Sorted Source Nodes: [input_153, input_154], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_34.run(buf204, arg293_1, arg294_1, arg295_1, arg296_1, 21560, stream=raw_stream0)
            del arg293_1
            del arg294_1
            del arg295_1
            del arg296_1
            assert_size_stride(arg297_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf205 = buf192; del buf192  # reuse
            # Topologically Sorted Source Nodes: [input_153, input_154, input_155], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg297_1, buf205, 3520, 9, stream=raw_stream0)
            del arg297_1
            # Topologically Sorted Source Nodes: [input_153, input_154, input_155], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf206 = extern_kernels.convolution(buf204, buf205, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf206, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf204
            assert_size_stride_grouped((arg298_1, arg299_1, arg300_1, arg301_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf207 = buf206; del buf206  # reuse
            buf208 = reinterpret_tensor(buf199, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf199  # reuse
            buf209 = reinterpret_tensor(buf208, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [input_156, input_157, scale_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf207, buf209, arg298_1, arg299_1, arg300_1, arg301_1, 440, 49, stream=raw_stream0)
            del arg298_1
            del arg299_1
            del arg300_1
            del arg301_1
            assert_size_stride(arg302_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_70, scale_71], Original ATen: [aten.mean, aten.convolution]
            buf210 = extern_kernels.convolution(buf209, arg302_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf210, (1, 110, 1, 1), (110, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg302_1
            del buf209
            assert_size_stride(arg303_1, (110, ), (1, ), 'input')
            buf211 = buf210; del buf210  # reuse
            # Topologically Sorted Source Nodes: [scale_70, scale_71, scale_72], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_35.run(buf211, arg303_1, 110, stream=raw_stream0)
            del arg303_1
            assert_size_stride(arg304_1, (440, 110, 1, 1), (110, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_70, scale_71, scale_72, scale_73], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf212 = extern_kernels.convolution(buf211, arg304_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf212, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg304_1
            del buf211
            assert_size_stride(arg305_1, (440, ), (1, ), 'input')
            buf213 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [scale_70, scale_71, scale_72, scale_73, scale_74, input_158], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf213, buf212, arg305_1, 21560, stream=raw_stream0)
            del arg305_1
            assert_size_stride(arg306_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_70, scale_71, scale_72, scale_73, scale_74, input_158, input_159], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf214 = extern_kernels.convolution(buf213, arg306_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf214, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg306_1
            del buf213
            assert_size_stride_grouped((arg307_1, arg308_1, arg309_1, arg310_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf215 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [input_160, x_14, input_161], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_36.run(buf215, buf214, arg307_1, arg308_1, arg309_1, arg310_1, 21560, stream=raw_stream0)
            del arg307_1
            del arg308_1
            del arg309_1
            del arg310_1
            del buf214
            assert_size_stride(arg311_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_162], Original ATen: [aten.convolution]
            buf216 = extern_kernels.convolution(buf215, arg311_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf216, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg311_1
            assert_size_stride_grouped((arg312_1, arg313_1, arg314_1, arg315_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf217 = buf216; del buf216  # reuse
            # Topologically Sorted Source Nodes: [input_163, input_164], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_34.run(buf217, arg312_1, arg313_1, arg314_1, arg315_1, 21560, stream=raw_stream0)
            del arg312_1
            del arg313_1
            del arg314_1
            del arg315_1
            assert_size_stride(arg316_1, (440, 8, 3, 3), (72, 9, 3, 1), 'input')
            buf218 = buf205; del buf205  # reuse
            # Topologically Sorted Source Nodes: [input_163, input_164, input_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_30.run(arg316_1, buf218, 3520, 9, stream=raw_stream0)
            del arg316_1
            # Topologically Sorted Source Nodes: [input_163, input_164, input_165], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf219 = extern_kernels.convolution(buf217, buf218, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=55, bias=None)
            assert_tensor_metadata(buf219, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del buf217
            del buf218
            assert_size_stride_grouped((arg317_1, arg318_1, arg319_1, arg320_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf220 = buf219; del buf219  # reuse
            buf221 = reinterpret_tensor(buf212, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf212  # reuse
            buf222 = reinterpret_tensor(buf221, (1, 440, 1, 1), (440, 1, 1, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [input_166, input_167, scale_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_relu_31.run(buf220, buf222, arg317_1, arg318_1, arg319_1, arg320_1, 440, 49, stream=raw_stream0)
            del arg317_1
            del arg318_1
            del arg319_1
            del arg320_1
            assert_size_stride(arg321_1, (110, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_75, scale_76], Original ATen: [aten.mean, aten.convolution]
            buf223 = extern_kernels.convolution(buf222, arg321_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf223, (1, 110, 1, 1), (110, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg321_1
            del buf222
            assert_size_stride(arg322_1, (110, ), (1, ), 'input')
            buf224 = buf223; del buf223  # reuse
            # Topologically Sorted Source Nodes: [scale_75, scale_76, scale_77], Original ATen: [aten.mean, aten.convolution, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_relu_35.run(buf224, arg322_1, 110, stream=raw_stream0)
            del arg322_1
            assert_size_stride(arg323_1, (440, 110, 1, 1), (110, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_75, scale_76, scale_77, scale_78], Original ATen: [aten.mean, aten.convolution, aten.relu]
            buf225 = extern_kernels.convolution(buf224, arg323_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf225, (1, 440, 1, 1), (440, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg323_1
            del buf224
            assert_size_stride(arg324_1, (440, ), (1, ), 'input')
            buf226 = buf220; del buf220  # reuse
            # Topologically Sorted Source Nodes: [scale_75, scale_76, scale_77, scale_78, scale_79, input_168], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_relu_sigmoid_32.run(buf226, buf225, arg324_1, 21560, stream=raw_stream0)
            del arg324_1
            assert_size_stride(arg325_1, (440, 440, 1, 1), (440, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [scale_75, scale_76, scale_77, scale_78, scale_79, input_168, input_169], Original ATen: [aten.mean, aten.convolution, aten.relu, aten.sigmoid, aten.mul]
            buf227 = extern_kernels.convolution(buf226, arg325_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf227, (1, 440, 7, 7), (21560, 1, 3080, 440), torch.float32, 'torch.ops.aten.convolution.default')
            del arg325_1
            del buf226
            assert_size_stride_grouped((arg326_1, arg327_1, arg328_1, arg329_1), ((440, ), (440, ), (440, ), (440, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf228 = reinterpret_tensor(buf225, (1, 440, 1, 1), (440, 1, 440, 440), 0); del buf225  # reuse
            buf229 = buf228; del buf228  # reuse
            # Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_37.run(buf229, buf215, buf227, arg326_1, arg327_1, arg328_1, arg329_1, 440, 49, stream=raw_stream0)
            del arg326_1
            del arg327_1
            del arg328_1
            del arg329_1
            del buf215
            del buf227
            assert_size_stride_grouped((arg331_1, arg330_1), ((1000, ), (1000, 440)), ((1, ), (440, 1)), 'input')
            buf230 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_170, x_15, input_171, x_16, x_17, x_18], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg331_1, reinterpret_tensor(buf229, (1, 440), (0, 1), 0), reinterpret_tensor(arg330_1, (440, 1000), (1, 440), 0), alpha=1, beta=1, out=buf230)
            del arg330_1
            del arg331_1
            del buf229
        return (buf230, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 224, 224), (3, 1, 672, 3), device='cuda:0', dtype=torch.float32)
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

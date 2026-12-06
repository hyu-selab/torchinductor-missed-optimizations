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


# kernel path: /workspace/work/survey/cache/yq/cyq5gur6pp3mgc4akh3e3mjshv4dkrmlpi23heeburi5nqlaliia.py
# Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_7 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
#   input_8 => relu_1
#   input_9 => convolution_3
# Graph fragment:
#   %arg16_1 : Tensor "f32[32, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg16_1]
#   %unsqueeze_16 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg12_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_2, %unsqueeze_17), kwargs = {})
#   %add_4 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_4 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg14_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_5 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg15_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %unsqueeze_23), kwargs = {})
#   %relu_1 : Tensor "f32[1, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_5,), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_1, %arg16_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 2), kwargs = {})
#   return %buf6
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_2', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 36864, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_2(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ng/cng4kpoebhlxqz7zj7zanbmh7v7gnljojzlngh2ptljavaassnk7.py
# Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_10 => add_6, add_7, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_11 => relu_2
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg17_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %unsqueeze_24 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %add_6 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg20_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_7 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   %relu_2 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_7,), kwargs = {})
#   return %relu_2
triton_poi_fused__native_batch_norm_legit_no_training_relu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1204736}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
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


# kernel path: /workspace/work/survey/cache/34/c34yhezt5zb4nqwxrjmugkz74lvellfpilkkfsmk4e5lnn3y46qx.py
# Topologically Sorted Source Nodes: [input_5, input_13, x, input_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_13 => add_8, add_9, mul_8, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   input_14 => relu_3
#   input_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   x => add_10
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %convolution_4 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg22_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %arg25_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %add_10 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=add_10]
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_2 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_3 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   %unsqueeze_32 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg22_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %add_8 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg23_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg25_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_9 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %unsqueeze_39), kwargs = {})
#   %add_10 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %add_9), kwargs = {})
#   %relu_3 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_10,), kwargs = {})
#   return %add_10,%relu_3
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1606656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100352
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
    tmp24 = tl.full([1], 0, tl.int32)
    tmp25 = tl.maximum(tmp24, tmp23, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/u6/cu6m5xnbi5x7qnkfe56svzrgkm77tuw7qwmf7wb4dzpd5kyejgli.py
# Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_18 => add_13, add_14, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_19 => relu_4
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 64, 56, 56][200704, 1, 3584, 64]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg32_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %unsqueeze_48 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_49), kwargs = {})
#   %add_13 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg33_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   %relu_4 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_14,), kwargs = {})
#   return %relu_4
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2409472}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2a/c2apd2xepvqzgpfo5hvyvzbswx2tgrorznswda4nztpwvypnwom6.py
# Topologically Sorted Source Nodes: [input_18, input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_18 => add_13, add_14, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_19 => relu_4
#   input_20 => convolution_7
# Graph fragment:
#   %arg36_1 : Tensor "f32[64, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg36_1]
#   %unsqueeze_48 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_49), kwargs = {})
#   %add_13 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg33_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_13,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_14 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   %relu_4 : Tensor "f32[1, 64, 56, 56][200704, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_14,), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_4, %arg36_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 4), kwargs = {})
#   return %buf15
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 73728, 'x': 36864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/sj/csjeydjd2tms2czkmchlr5ssfykduzanluj7w7pu6obqbl6aq72x.py
# Topologically Sorted Source Nodes: [input_21, input_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_21 => add_15, add_16, mul_14, mul_15, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   input_22 => relu_5
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg37_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %arg39_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg40_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %unsqueeze_56 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %add_15 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg38_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_16 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_63), kwargs = {})
#   %relu_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_16,), kwargs = {})
#   return %relu_5
triton_poi_fused__native_batch_norm_legit_no_training_relu_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 603136}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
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


# kernel path: /workspace/work/survey/cache/an/cantb6vvhtadce6hstmvew2ipiuofy4ruljfm75q2m65sqdu222s.py
# Topologically Sorted Source Nodes: [input_16, input_24, x_1, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_16 => add_11, add_12, mul_10, mul_11, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   input_24 => add_17, add_18, mul_16, mul_17, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   input_25 => relu_6
#   x_1 => add_19
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg27_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %convolution_8 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=convolution_8]
#   %arg42_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %arg44_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %arg45_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %add_19 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=add_19]
#   %unsqueeze_40 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg27_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_41), kwargs = {})
#   %add_11 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_12 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_47), kwargs = {})
#   %unsqueeze_64 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_8, %unsqueeze_65), kwargs = {})
#   %add_17 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_16 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg44_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_17 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_71), kwargs = {})
#   %add_19 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_12, %add_18), kwargs = {})
#   %relu_6 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_19,), kwargs = {})
#   return %add_19,%relu_6
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 804864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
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


# kernel path: /workspace/work/survey/cache/hj/chjhnb4zbq6pj5hvevuls2ksego43nrso4ruy7araw4f24wpkm54.py
# Topologically Sorted Source Nodes: [input_33, x_2, input_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_33 => add_24, add_25, mul_22, mul_23, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   input_34 => relu_9
#   x_2 => add_26
# Graph fragment:
#   %relu_6 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=relu_6]
#   %convolution_11 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg57_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %arg58_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %arg59_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %unsqueeze_88 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_24 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg58_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_24,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg60_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_25 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_95), kwargs = {})
#   %add_26 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_6, %add_25), kwargs = {})
#   %relu_9 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_26,), kwargs = {})
#   return %relu_9
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 803840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 50176
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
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


# kernel path: /workspace/work/survey/cache/kz/ckz67ujq5bj3hkajykhc72nrdvlhzimok653ij75j5joe6ddyvqj.py
# Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_38 => add_29, add_30, mul_26, mul_27, rsqrt_13, sub_13, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
#   input_39 => relu_10
# Graph fragment:
#   %convolution_13 : Tensor "f32[1, 160, 28, 28][125440, 1, 4480, 160]cuda:0" = PlaceHolder[target=convolution_13]
#   %arg67_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg67_1]
#   %arg68_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %arg69_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %arg70_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %unsqueeze_104 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %sub_13 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_105), kwargs = {})
#   %add_29 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg68_1, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_13, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg69_1, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_27 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg70_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_30 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %unsqueeze_111), kwargs = {})
#   %relu_10 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_30,), kwargs = {})
#   return %relu_10
triton_poi_fused__native_batch_norm_legit_no_training_relu_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1507840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 125440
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
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l3/cl3of44fazxvucxjocscpzatckioz3nydh3fpxaeoyl7z4qi4csq.py
# Topologically Sorted Source Nodes: [input_38, input_39, input_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_38 => add_29, add_30, mul_26, mul_27, rsqrt_13, sub_13, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
#   input_39 => relu_10
#   input_40 => convolution_14
# Graph fragment:
#   %arg71_1 : Tensor "f32[160, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg71_1]
#   %unsqueeze_104 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %sub_13 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_13, %unsqueeze_105), kwargs = {})
#   %add_29 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg68_1, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_13, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg69_1, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_27 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg70_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_30 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %unsqueeze_111), kwargs = {})
#   %relu_10 : Tensor "f32[1, 160, 28, 28][125440, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_30,), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_10, %arg71_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 10), kwargs = {})
#   return %buf31
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 184320, 'x': 92160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2560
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


# kernel path: /workspace/work/survey/cache/vy/cvyiyi2ibdkucbiwoclmrnd6aaihlaccedszpv4aqais26wltkyd.py
# Topologically Sorted Source Nodes: [input_41, input_42], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_41 => add_31, add_32, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   input_42 => relu_11
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_14]
#   %arg72_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %arg73_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %arg74_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %arg75_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %unsqueeze_112 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_31 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_31,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg74_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_29 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg75_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_32 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_119), kwargs = {})
#   %relu_11 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_32,), kwargs = {})
#   return %relu_11
triton_poi_fused__native_batch_norm_legit_no_training_relu_12 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_12', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 378880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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
    tmp12 = tl.full([1], 0, tl.int32)
    tmp13 = tl.maximum(tmp12, tmp11, tl.PropagateNan.ALL)
    tl.store(in_out_ptr0 + (x2), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qc/cqcfzq5aucxcqere2qvmrk6i5fqrt5m44uwjmj4hm6ux2mqkfudj.py
# Topologically Sorted Source Nodes: [input_36, input_44, x_3, input_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_36 => add_27, add_28, mul_24, mul_25, rsqrt_12, sub_12, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99
#   input_44 => add_33, add_34, mul_30, mul_31, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
#   input_45 => relu_12
#   x_3 => add_35
# Graph fragment:
#   %convolution_12 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_12]
#   %arg62_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %arg63_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %arg64_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %convolution_15 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg77_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %arg78_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %arg80_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %add_35 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=add_35]
#   %unsqueeze_96 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_97), kwargs = {})
#   %add_27 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg63_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_27,), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg65_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %add_28 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_103), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg77_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %add_33 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg78_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_30 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_31 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg80_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_34 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %unsqueeze_127), kwargs = {})
#   %add_35 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_28, %add_34), kwargs = {})
#   %relu_12 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_35,), kwargs = {})
#   return %add_35,%relu_12
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 506880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/m2/cm2epgdsilj3a4xklyqn72pb22utml4ydqj34bka2w2sx7vpvzox.py
# Topologically Sorted Source Nodes: [input_53, x_4, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_53 => add_40, add_41, mul_36, mul_37, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   input_54 => relu_15
#   x_4 => add_42
# Graph fragment:
#   %relu_12 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=relu_12]
#   %convolution_18 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=convolution_18]
#   %arg92_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg92_1]
#   %arg93_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %arg95_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %unsqueeze_144 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg92_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_18, %unsqueeze_145), kwargs = {})
#   %add_40 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg93_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[160][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_36 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg94_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_37 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[160, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg95_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[160, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_41 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %unsqueeze_151), kwargs = {})
#   %add_42 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_12, %add_41), kwargs = {})
#   %relu_15 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_42,), kwargs = {})
#   return %relu_15
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 504320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 31360
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 160)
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


# kernel path: /workspace/work/survey/cache/z4/cz4hy3gauilmch7lufkaaq3wtuaovajaw4kckgwc6g3m6chzplox.py
# Topologically Sorted Source Nodes: [input_103, input_104], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_103 => add_80, add_81, mul_70, mul_71, rsqrt_35, sub_35, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287
#   input_104 => relu_31
# Graph fragment:
#   %convolution_35 : Tensor "f32[1, 400, 14, 14][78400, 1, 5600, 400]cuda:0" = PlaceHolder[target=convolution_35]
#   %arg177_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg177_1]
#   %arg178_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %arg179_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg179_1]
#   %arg180_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %unsqueeze_280 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg177_1, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_281), kwargs = {})
#   %add_80 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg178_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg179_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %mul_71 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %unsqueeze_285), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg180_1, -1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, -1), kwargs = {})
#   %add_81 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_71, %unsqueeze_287), kwargs = {})
#   %relu_31 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_81,), kwargs = {})
#   return %relu_31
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 947200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 78400
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 400)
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


# kernel path: /workspace/work/survey/cache/t4/ct4wobhvjds2biud75nlwul4mrnli2xsm7ongvqa3wwvon3bx2yq.py
# Topologically Sorted Source Nodes: [input_103, input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
# Source node to ATen node mapping:
#   input_103 => add_80, add_81, mul_70, mul_71, rsqrt_35, sub_35, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287
#   input_104 => relu_31
#   input_105 => convolution_36
# Graph fragment:
#   %arg181_1 : Tensor "f32[400, 16, 3, 3][144, 9, 3, 1]cuda:0" = PlaceHolder[target=arg181_1]
#   %unsqueeze_280 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg177_1, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %sub_35 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_35, %unsqueeze_281), kwargs = {})
#   %add_80 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg178_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg179_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %mul_71 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %unsqueeze_285), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg180_1, -1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, -1), kwargs = {})
#   %add_81 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_71, %unsqueeze_287), kwargs = {})
#   %relu_31 : Tensor "f32[1, 400, 14, 14][78400, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_81,), kwargs = {})
#   %convolution_36 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%relu_31, %arg181_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 25), kwargs = {})
#   return %buf82
triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 460800, 'x': 230400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 6400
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


# kernel path: /workspace/work/survey/cache/x6/cx64r6ycytn7kcedcslb6ldjxz46zeddiizfrlnsun6hukkn35ry.py
# Topologically Sorted Source Nodes: [input_106, input_107], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
# Source node to ATen node mapping:
#   input_106 => add_82, add_83, mul_72, mul_73, rsqrt_36, sub_36, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, unsqueeze_294, unsqueeze_295
#   input_107 => relu_32
# Graph fragment:
#   %convolution_36 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=convolution_36]
#   %arg182_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %arg184_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg184_1]
#   %arg185_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %unsqueeze_288 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, -1), kwargs = {})
#   %sub_36 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_36, %unsqueeze_289), kwargs = {})
#   %add_82 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg183_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_290, -1), kwargs = {})
#   %mul_72 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_291), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg184_1, -1), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, -1), kwargs = {})
#   %mul_73 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %unsqueeze_293), kwargs = {})
#   %unsqueeze_294 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_294, -1), kwargs = {})
#   %add_83 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %unsqueeze_295), kwargs = {})
#   %relu_32 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_83,), kwargs = {})
#   return %relu_32
triton_poi_fused__native_batch_norm_legit_no_training_relu_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_relu_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_relu_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 241600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_relu_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 19600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 400)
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


# kernel path: /workspace/work/survey/cache/xh/cxh72zrrg3ljxswdvuzqmnkfqpxmrexcd47itoy6xl6c7blj4u6x.py
# Topologically Sorted Source Nodes: [input_101, input_109, x_10, input_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_101 => add_78, add_79, mul_68, mul_69, rsqrt_34, sub_34, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279
#   input_109 => add_84, add_85, mul_74, mul_75, rsqrt_37, sub_37, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303
#   input_110 => relu_33
#   x_10 => add_86
# Graph fragment:
#   %convolution_34 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=convolution_34]
#   %arg172_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg172_1]
#   %arg173_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg173_1]
#   %arg174_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg174_1]
#   %arg175_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %convolution_37 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=convolution_37]
#   %arg187_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg187_1]
#   %arg188_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg188_1]
#   %arg189_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg189_1]
#   %arg190_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg190_1]
#   %add_86 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=add_86]
#   %unsqueeze_272 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg172_1, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %sub_34 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_273), kwargs = {})
#   %add_78 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg173_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_78,), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %mul_68 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %unsqueeze_275), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg174_1, -1), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, -1), kwargs = {})
#   %mul_69 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %unsqueeze_277), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg175_1, -1), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, -1), kwargs = {})
#   %add_79 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %unsqueeze_279), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, -1), kwargs = {})
#   %sub_37 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_37, %unsqueeze_297), kwargs = {})
#   %add_84 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg188_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_84,), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, -1), kwargs = {})
#   %mul_74 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_299), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg189_1, -1), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, -1), kwargs = {})
#   %mul_75 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %unsqueeze_301), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg190_1, -1), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, -1), kwargs = {})
#   %add_85 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %unsqueeze_303), kwargs = {})
#   %add_86 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_79, %add_85), kwargs = {})
#   %relu_33 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_86,), kwargs = {})
#   return %add_86,%relu_33
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 326400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, xnumel, XBLOCK : tl.constexpr):
    xnumel = 19600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 400)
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


# kernel path: /workspace/work/survey/cache/ht/chtcch7hq3neqj25rnh2pezfsgx6kv3zwtqlx5mnezlq2ituobvy.py
# Topologically Sorted Source Nodes: [input_118, x_11, input_119], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
# Source node to ATen node mapping:
#   input_118 => add_91, add_92, mul_80, mul_81, rsqrt_40, sub_40, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323, unsqueeze_324, unsqueeze_325, unsqueeze_326, unsqueeze_327
#   input_119 => relu_36
#   x_11 => add_93
# Graph fragment:
#   %relu_33 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=relu_33]
#   %convolution_40 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=convolution_40]
#   %arg202_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg202_1]
#   %arg203_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg203_1]
#   %arg204_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg204_1]
#   %arg205_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %unsqueeze_320 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg202_1, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_40, %unsqueeze_321), kwargs = {})
#   %add_91 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg203_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_91,), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_323), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg204_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_325), kwargs = {})
#   %unsqueeze_326 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg205_1, -1), kwargs = {})
#   %unsqueeze_327 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_326, -1), kwargs = {})
#   %add_92 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_327), kwargs = {})
#   %add_93 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_33, %add_92), kwargs = {})
#   %relu_36 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.relu.default](args = (%add_93,), kwargs = {})
#   return %relu_36
triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 320000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 19600
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 400)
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


# kernel path: /workspace/work/survey/cache/my/cmyvvkl6vjpnsjgcflkeszqd4ax7ypcjs2mqgua3k62xtyy367kq.py
# Topologically Sorted Source Nodes: [input_208, x_21, input_209, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
# Source node to ATen node mapping:
#   input_208 => add_161, add_162, mul_140, mul_141, rsqrt_70, sub_70, unsqueeze_560, unsqueeze_561, unsqueeze_562, unsqueeze_563, unsqueeze_564, unsqueeze_565, unsqueeze_566, unsqueeze_567
#   input_209 => relu_66
#   x_21 => add_163
#   x_22 => mean
# Graph fragment:
#   %relu_63 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=relu_63]
#   %convolution_70 : Tensor "f32[1, 400, 7, 7][19600, 1, 2800, 400]cuda:0" = PlaceHolder[target=convolution_70]
#   %arg352_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg352_1]
#   %arg353_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg353_1]
#   %arg354_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg354_1]
#   %arg355_1 : Tensor "f32[400][1]cuda:0" = PlaceHolder[target=arg355_1]
#   %buf164 : Tensor "f32[1, 400, 1, 1][400, 1, 400, 400]cuda:0" = PlaceHolder[target=buf164]
#   %unsqueeze_560 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg352_1, -1), kwargs = {})
#   %unsqueeze_561 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_560, -1), kwargs = {})
#   %sub_70 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_70, %unsqueeze_561), kwargs = {})
#   %add_161 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg353_1, 1e-05), kwargs = {})
#   %rsqrt_70 : Tensor "f32[400][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_161,), kwargs = {})
#   %unsqueeze_562 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_70, -1), kwargs = {})
#   %unsqueeze_563 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_562, -1), kwargs = {})
#   %mul_140 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_70, %unsqueeze_563), kwargs = {})
#   %unsqueeze_564 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg354_1, -1), kwargs = {})
#   %unsqueeze_565 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_564, -1), kwargs = {})
#   %mul_141 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_140, %unsqueeze_565), kwargs = {})
#   %unsqueeze_566 : Tensor "f32[400, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg355_1, -1), kwargs = {})
#   %unsqueeze_567 : Tensor "f32[400, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_566, -1), kwargs = {})
#   %add_162 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_141, %unsqueeze_567), kwargs = {})
#   %add_163 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%relu_63, %add_162), kwargs = {})
#   %relu_66 : Tensor "f32[1, 400, 7, 7][19600, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%add_163,), kwargs = {})
#   %mean : Tensor "f32[1, 400, 1, 1][400, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%relu_66, [-1, -2], True), kwargs = {})
#   return %buf164,%mean
triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_20 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_20', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 166400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 400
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
    tmp0 = tl.load(in_ptr0 + (x0 + 400*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 400*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1 = args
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
            assert_size_stride(arg6_1, (32, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_4], Original ATen: [aten.convolution]
            buf3 = extern_kernels.convolution(buf2, arg6_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf3, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride(arg11_1, (32, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6], Original ATen: [aten.convolution]
            buf4 = extern_kernels.convolution(buf2, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf4, (1, 32, 112, 112), (401408, 1, 3584, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf2
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf5 = buf4; del buf4  # reuse
            # Topologically Sorted Source Nodes: [input_7, input_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_1.run(buf5, arg12_1, arg13_1, arg14_1, arg15_1, 401408, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            assert_size_stride(arg16_1, (32, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf6 = empty_strided_cuda((32, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_2.run(arg16_1, buf6, 512, 9, stream=raw_stream0)
            del arg16_1
            # Topologically Sorted Source Nodes: [input_7, input_8, input_9], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf7 = extern_kernels.convolution(buf5, buf6, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=2, bias=None)
            assert_tensor_metadata(buf7, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf5
            del buf6
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [input_10, input_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_3.run(buf8, arg17_1, arg18_1, arg19_1, arg20_1, 100352, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            assert_size_stride(arg21_1, (32, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_10, input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf9 = extern_kernels.convolution(buf8, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf9, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf8
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1, arg22_1, arg23_1, arg24_1, arg25_1), ((32, ), (32, ), (32, ), (32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf10 = buf3; del buf3  # reuse
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [input_5, input_13, x, input_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_4.run(buf11, arg7_1, arg8_1, arg9_1, arg10_1, buf9, arg22_1, arg23_1, arg24_1, arg25_1, 100352, stream=raw_stream0)
            del arg10_1
            del arg22_1
            del arg23_1
            del arg24_1
            del arg25_1
            del arg7_1
            del arg8_1
            del arg9_1
            del buf9
            assert_size_stride(arg26_1, (64, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_14, input_15], Original ATen: [aten.relu, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg26_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg26_1
            assert_size_stride(arg31_1, (64, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_17], Original ATen: [aten.convolution]
            buf13 = extern_kernels.convolution(buf11, arg31_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf13, (1, 64, 56, 56), (200704, 1, 3584, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            del buf11
            assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf14 = buf13; del buf13  # reuse
            # Topologically Sorted Source Nodes: [input_18, input_19], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_5.run(buf14, arg32_1, arg33_1, arg34_1, arg35_1, 200704, stream=raw_stream0)
            del arg32_1
            del arg33_1
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (64, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf15 = empty_strided_cuda((64, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_18, input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6.run(arg36_1, buf15, 1024, 9, stream=raw_stream0)
            del arg36_1
            # Topologically Sorted Source Nodes: [input_18, input_19, input_20], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf16 = extern_kernels.convolution(buf14, buf15, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=4, bias=None)
            assert_tensor_metadata(buf16, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf14
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            # Topologically Sorted Source Nodes: [input_21, input_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_7.run(buf17, arg37_1, arg38_1, arg39_1, arg40_1, 50176, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            del arg40_1
            assert_size_stride(arg41_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, input_22, input_23], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf18 = extern_kernels.convolution(buf17, arg41_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf18, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            del buf17
            assert_size_stride_grouped((arg27_1, arg28_1, arg29_1, arg30_1, arg42_1, arg43_1, arg44_1, arg45_1), ((64, ), (64, ), (64, ), (64, ), (64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf19 = buf12; del buf12  # reuse
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [input_16, input_24, x_1, input_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_8.run(buf20, arg27_1, arg28_1, arg29_1, arg30_1, buf18, arg42_1, arg43_1, arg44_1, arg45_1, 50176, stream=raw_stream0)
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            del buf18
            assert_size_stride(arg46_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_25, input_26], Original ATen: [aten.relu, aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg46_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1, arg50_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf22 = buf21; del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_7.run(buf22, arg47_1, arg48_1, arg49_1, arg50_1, 50176, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            assert_size_stride(arg51_1, (64, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf23 = buf15; del buf15  # reuse
            # Topologically Sorted Source Nodes: [input_27, input_28, input_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_6.run(arg51_1, buf23, 1024, 9, stream=raw_stream0)
            del arg51_1
            # Topologically Sorted Source Nodes: [input_27, input_28, input_29], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf24 = extern_kernels.convolution(buf22, buf23, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=4, bias=None)
            assert_tensor_metadata(buf24, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf22
            del buf23
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf25 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_30, input_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_7.run(buf25, arg52_1, arg53_1, arg54_1, arg55_1, 50176, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride(arg56_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, input_31, input_32], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf26 = extern_kernels.convolution(buf25, arg56_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf26, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg56_1
            del buf25
            assert_size_stride_grouped((arg57_1, arg58_1, arg59_1, arg60_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [input_33, x_2, input_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_9.run(buf27, buf26, arg57_1, arg58_1, arg59_1, arg60_1, 50176, stream=raw_stream0)
            del arg57_1
            del arg58_1
            del arg59_1
            del arg60_1
            del buf26
            assert_size_stride(arg61_1, (160, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_35], Original ATen: [aten.convolution]
            buf28 = extern_kernels.convolution(buf27, arg61_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf28, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg61_1
            assert_size_stride(arg66_1, (160, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_37], Original ATen: [aten.convolution]
            buf29 = extern_kernels.convolution(buf27, arg66_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 160, 28, 28), (125440, 1, 4480, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg66_1
            del buf27
            assert_size_stride_grouped((arg67_1, arg68_1, arg69_1, arg70_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_10.run(buf30, arg67_1, arg68_1, arg69_1, arg70_1, 125440, stream=raw_stream0)
            del arg67_1
            del arg68_1
            del arg69_1
            del arg70_1
            assert_size_stride(arg71_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf31 = empty_strided_cuda((160, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_38, input_39, input_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg71_1, buf31, 2560, 9, stream=raw_stream0)
            del arg71_1
            # Topologically Sorted Source Nodes: [input_38, input_39, input_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf32 = extern_kernels.convolution(buf30, buf31, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf32, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf30
            assert_size_stride_grouped((arg72_1, arg73_1, arg74_1, arg75_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [input_41, input_42], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf33, arg72_1, arg73_1, arg74_1, arg75_1, 31360, stream=raw_stream0)
            del arg72_1
            del arg73_1
            del arg74_1
            del arg75_1
            assert_size_stride(arg76_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_41, input_42, input_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf34 = extern_kernels.convolution(buf33, arg76_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf34, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            del buf33
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1, arg65_1, arg77_1, arg78_1, arg79_1, arg80_1), ((160, ), (160, ), (160, ), (160, ), (160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf35 = buf28; del buf28  # reuse
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [input_36, input_44, x_3, input_45], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_13.run(buf36, arg62_1, arg63_1, arg64_1, arg65_1, buf34, arg77_1, arg78_1, arg79_1, arg80_1, 31360, stream=raw_stream0)
            del arg62_1
            del arg63_1
            del arg64_1
            del arg65_1
            del arg77_1
            del arg78_1
            del arg79_1
            del arg80_1
            del buf34
            assert_size_stride(arg81_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45, input_46], Original ATen: [aten.relu, aten.convolution]
            buf37 = extern_kernels.convolution(buf36, arg81_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf37, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg81_1
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1, arg85_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf38 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [input_47, input_48], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf38, arg82_1, arg83_1, arg84_1, arg85_1, 31360, stream=raw_stream0)
            del arg82_1
            del arg83_1
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf39 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_47, input_48, input_49], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg86_1, buf39, 2560, 9, stream=raw_stream0)
            del arg86_1
            # Topologically Sorted Source Nodes: [input_47, input_48, input_49], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf40 = extern_kernels.convolution(buf38, buf39, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf40, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf38
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1, arg90_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf41 = buf40; del buf40  # reuse
            # Topologically Sorted Source Nodes: [input_50, input_51], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf41, arg87_1, arg88_1, arg89_1, arg90_1, 31360, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            del arg90_1
            assert_size_stride(arg91_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_50, input_51, input_52], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf42 = extern_kernels.convolution(buf41, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf42, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf41
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = buf36; del buf36  # reuse
            # Topologically Sorted Source Nodes: [input_53, x_4, input_54], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf43, buf42, arg92_1, arg93_1, arg94_1, arg95_1, 31360, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            del buf42
            assert_size_stride(arg96_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_55], Original ATen: [aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg96_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf44, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            assert_size_stride_grouped((arg97_1, arg98_1, arg99_1, arg100_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf45, arg97_1, arg98_1, arg99_1, arg100_1, 31360, stream=raw_stream0)
            del arg100_1
            del arg97_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg101_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf46 = buf39; del buf39  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57, input_58], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg101_1, buf46, 2560, 9, stream=raw_stream0)
            del arg101_1
            # Topologically Sorted Source Nodes: [input_56, input_57, input_58], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf47 = extern_kernels.convolution(buf45, buf46, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf47, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf45
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1, arg105_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_59, input_60], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf48, arg102_1, arg103_1, arg104_1, arg105_1, 31360, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del arg104_1
            del arg105_1
            assert_size_stride(arg106_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_59, input_60, input_61], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf49 = extern_kernels.convolution(buf48, arg106_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf49, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg106_1
            del buf48
            assert_size_stride_grouped((arg107_1, arg108_1, arg109_1, arg110_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf50 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [input_62, x_5, input_63], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf50, buf49, arg107_1, arg108_1, arg109_1, arg110_1, 31360, stream=raw_stream0)
            del arg107_1
            del arg108_1
            del arg109_1
            del arg110_1
            del buf49
            assert_size_stride(arg111_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten.convolution]
            buf51 = extern_kernels.convolution(buf50, arg111_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf51, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg111_1
            assert_size_stride_grouped((arg112_1, arg113_1, arg114_1, arg115_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf52 = buf51; del buf51  # reuse
            # Topologically Sorted Source Nodes: [input_65, input_66], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf52, arg112_1, arg113_1, arg114_1, arg115_1, 31360, stream=raw_stream0)
            del arg112_1
            del arg113_1
            del arg114_1
            del arg115_1
            assert_size_stride(arg116_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf53 = buf46; del buf46  # reuse
            # Topologically Sorted Source Nodes: [input_65, input_66, input_67], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg116_1, buf53, 2560, 9, stream=raw_stream0)
            del arg116_1
            # Topologically Sorted Source Nodes: [input_65, input_66, input_67], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf54 = extern_kernels.convolution(buf52, buf53, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf54, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf52
            assert_size_stride_grouped((arg117_1, arg118_1, arg119_1, arg120_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf55 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_68, input_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf55, arg117_1, arg118_1, arg119_1, arg120_1, 31360, stream=raw_stream0)
            del arg117_1
            del arg118_1
            del arg119_1
            del arg120_1
            assert_size_stride(arg121_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_68, input_69, input_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf56 = extern_kernels.convolution(buf55, arg121_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf56, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg121_1
            del buf55
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1, arg125_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf57 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [input_71, x_6, input_72], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf57, buf56, arg122_1, arg123_1, arg124_1, arg125_1, 31360, stream=raw_stream0)
            del arg122_1
            del arg123_1
            del arg124_1
            del arg125_1
            del buf56
            assert_size_stride(arg126_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_73], Original ATen: [aten.convolution]
            buf58 = extern_kernels.convolution(buf57, arg126_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf58, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg126_1
            assert_size_stride_grouped((arg127_1, arg128_1, arg129_1, arg130_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf59 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf59, arg127_1, arg128_1, arg129_1, arg130_1, 31360, stream=raw_stream0)
            del arg127_1
            del arg128_1
            del arg129_1
            del arg130_1
            assert_size_stride(arg131_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf60 = buf53; del buf53  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75, input_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg131_1, buf60, 2560, 9, stream=raw_stream0)
            del arg131_1
            # Topologically Sorted Source Nodes: [input_74, input_75, input_76], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf61 = extern_kernels.convolution(buf59, buf60, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf61, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf59
            assert_size_stride_grouped((arg132_1, arg133_1, arg134_1, arg135_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_77, input_78], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf62, arg132_1, arg133_1, arg134_1, arg135_1, 31360, stream=raw_stream0)
            del arg132_1
            del arg133_1
            del arg134_1
            del arg135_1
            assert_size_stride(arg136_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_77, input_78, input_79], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf63 = extern_kernels.convolution(buf62, arg136_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf63, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg136_1
            del buf62
            assert_size_stride_grouped((arg137_1, arg138_1, arg139_1, arg140_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf64 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [input_80, x_7, input_81], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf64, buf63, arg137_1, arg138_1, arg139_1, arg140_1, 31360, stream=raw_stream0)
            del arg137_1
            del arg138_1
            del arg139_1
            del arg140_1
            del buf63
            assert_size_stride(arg141_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_82], Original ATen: [aten.convolution]
            buf65 = extern_kernels.convolution(buf64, arg141_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf65, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg141_1
            assert_size_stride_grouped((arg142_1, arg143_1, arg144_1, arg145_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf66 = buf65; del buf65  # reuse
            # Topologically Sorted Source Nodes: [input_83, input_84], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf66, arg142_1, arg143_1, arg144_1, arg145_1, 31360, stream=raw_stream0)
            del arg142_1
            del arg143_1
            del arg144_1
            del arg145_1
            assert_size_stride(arg146_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf67 = buf60; del buf60  # reuse
            # Topologically Sorted Source Nodes: [input_83, input_84, input_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg146_1, buf67, 2560, 9, stream=raw_stream0)
            del arg146_1
            # Topologically Sorted Source Nodes: [input_83, input_84, input_85], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf68 = extern_kernels.convolution(buf66, buf67, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf68, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf66
            assert_size_stride_grouped((arg147_1, arg148_1, arg149_1, arg150_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf69 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_86, input_87], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf69, arg147_1, arg148_1, arg149_1, arg150_1, 31360, stream=raw_stream0)
            del arg147_1
            del arg148_1
            del arg149_1
            del arg150_1
            assert_size_stride(arg151_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_86, input_87, input_88], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf70 = extern_kernels.convolution(buf69, arg151_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf70, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg151_1
            del buf69
            assert_size_stride_grouped((arg152_1, arg153_1, arg154_1, arg155_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf64; del buf64  # reuse
            # Topologically Sorted Source Nodes: [input_89, x_8, input_90], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf71, buf70, arg152_1, arg153_1, arg154_1, arg155_1, 31360, stream=raw_stream0)
            del arg152_1
            del arg153_1
            del arg154_1
            del arg155_1
            del buf70
            assert_size_stride(arg156_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_91], Original ATen: [aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg156_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf72, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg156_1
            assert_size_stride_grouped((arg157_1, arg158_1, arg159_1, arg160_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf73 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf73, arg157_1, arg158_1, arg159_1, arg160_1, 31360, stream=raw_stream0)
            del arg157_1
            del arg158_1
            del arg159_1
            del arg160_1
            assert_size_stride(arg161_1, (160, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf74 = buf67; del buf67  # reuse
            # Topologically Sorted Source Nodes: [input_92, input_93, input_94], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_11.run(arg161_1, buf74, 2560, 9, stream=raw_stream0)
            del arg161_1
            # Topologically Sorted Source Nodes: [input_92, input_93, input_94], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf75 = extern_kernels.convolution(buf73, buf74, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=10, bias=None)
            assert_tensor_metadata(buf75, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf73
            del buf74
            assert_size_stride_grouped((arg162_1, arg163_1, arg164_1, arg165_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf76 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [input_95, input_96], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_12.run(buf76, arg162_1, arg163_1, arg164_1, arg165_1, 31360, stream=raw_stream0)
            del arg162_1
            del arg163_1
            del arg164_1
            del arg165_1
            assert_size_stride(arg166_1, (160, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_95, input_96, input_97], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf77 = extern_kernels.convolution(buf76, arg166_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf77, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del arg166_1
            del buf76
            assert_size_stride_grouped((arg167_1, arg168_1, arg169_1, arg170_1), ((160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf78 = buf71; del buf71  # reuse
            # Topologically Sorted Source Nodes: [input_98, x_9, input_99], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_14.run(buf78, buf77, arg167_1, arg168_1, arg169_1, arg170_1, 31360, stream=raw_stream0)
            del arg167_1
            del arg168_1
            del arg169_1
            del arg170_1
            del buf77
            assert_size_stride(arg171_1, (400, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_100], Original ATen: [aten.convolution]
            buf79 = extern_kernels.convolution(buf78, arg171_1, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg171_1
            assert_size_stride(arg176_1, (400, 160, 1, 1), (160, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102], Original ATen: [aten.convolution]
            buf80 = extern_kernels.convolution(buf78, arg176_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf80, (1, 400, 14, 14), (78400, 1, 5600, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg176_1
            del buf78
            assert_size_stride_grouped((arg177_1, arg178_1, arg179_1, arg180_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [input_103, input_104], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_15.run(buf81, arg177_1, arg178_1, arg179_1, arg180_1, 78400, stream=raw_stream0)
            del arg177_1
            del arg178_1
            del arg179_1
            del arg180_1
            assert_size_stride(arg181_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf82 = empty_strided_cuda((400, 16, 3, 3), (144, 1, 48, 16), torch.float32)
            # Topologically Sorted Source Nodes: [input_103, input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg181_1, buf82, 6400, 9, stream=raw_stream0)
            del arg181_1
            # Topologically Sorted Source Nodes: [input_103, input_104, input_105], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf83 = extern_kernels.convolution(buf81, buf82, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf83, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf81
            assert_size_stride_grouped((arg182_1, arg183_1, arg184_1, arg185_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf84 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [input_106, input_107], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf84, arg182_1, arg183_1, arg184_1, arg185_1, 19600, stream=raw_stream0)
            del arg182_1
            del arg183_1
            del arg184_1
            del arg185_1
            assert_size_stride(arg186_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_106, input_107, input_108], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf85 = extern_kernels.convolution(buf84, arg186_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf85, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            del buf84
            assert_size_stride_grouped((arg172_1, arg173_1, arg174_1, arg175_1, arg187_1, arg188_1, arg189_1, arg190_1), ((400, ), (400, ), (400, ), (400, ), (400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf86 = buf79; del buf79  # reuse
            buf87 = buf86; del buf86  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_109, x_10, input_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_18.run(buf87, arg172_1, arg173_1, arg174_1, arg175_1, buf85, arg187_1, arg188_1, arg189_1, arg190_1, 19600, stream=raw_stream0)
            del arg172_1
            del arg173_1
            del arg174_1
            del arg175_1
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            del buf85
            assert_size_stride(arg191_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_110, input_111], Original ATen: [aten.relu, aten.convolution]
            buf88 = extern_kernels.convolution(buf87, arg191_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf88, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg191_1
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1, arg195_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf89 = buf88; del buf88  # reuse
            # Topologically Sorted Source Nodes: [input_112, input_113], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf89, arg192_1, arg193_1, arg194_1, arg195_1, 19600, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            assert_size_stride(arg196_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf90 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [input_112, input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg196_1, buf90, 6400, 9, stream=raw_stream0)
            del arg196_1
            # Topologically Sorted Source Nodes: [input_112, input_113, input_114], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf91 = extern_kernels.convolution(buf89, buf90, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf91, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf89
            assert_size_stride_grouped((arg197_1, arg198_1, arg199_1, arg200_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf92 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_115, input_116], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf92, arg197_1, arg198_1, arg199_1, arg200_1, 19600, stream=raw_stream0)
            del arg197_1
            del arg198_1
            del arg199_1
            del arg200_1
            assert_size_stride(arg201_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_115, input_116, input_117], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg201_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg201_1
            del buf92
            assert_size_stride_grouped((arg202_1, arg203_1, arg204_1, arg205_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_118, x_11, input_119], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf94, buf93, arg202_1, arg203_1, arg204_1, arg205_1, 19600, stream=raw_stream0)
            del arg202_1
            del arg203_1
            del arg204_1
            del arg205_1
            del buf93
            assert_size_stride(arg206_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120], Original ATen: [aten.convolution]
            buf95 = extern_kernels.convolution(buf94, arg206_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf95, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg206_1
            assert_size_stride_grouped((arg207_1, arg208_1, arg209_1, arg210_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf96 = buf95; del buf95  # reuse
            # Topologically Sorted Source Nodes: [input_121, input_122], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf96, arg207_1, arg208_1, arg209_1, arg210_1, 19600, stream=raw_stream0)
            del arg207_1
            del arg208_1
            del arg209_1
            del arg210_1
            assert_size_stride(arg211_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf97 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [input_121, input_122, input_123], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg211_1, buf97, 6400, 9, stream=raw_stream0)
            del arg211_1
            # Topologically Sorted Source Nodes: [input_121, input_122, input_123], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf98 = extern_kernels.convolution(buf96, buf97, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf98, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf96
            assert_size_stride_grouped((arg212_1, arg213_1, arg214_1, arg215_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [input_124, input_125], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf99, arg212_1, arg213_1, arg214_1, arg215_1, 19600, stream=raw_stream0)
            del arg212_1
            del arg213_1
            del arg214_1
            del arg215_1
            assert_size_stride(arg216_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_124, input_125, input_126], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg216_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf100, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg216_1
            del buf99
            assert_size_stride_grouped((arg217_1, arg218_1, arg219_1, arg220_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [input_127, x_12, input_128], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf101, buf100, arg217_1, arg218_1, arg219_1, arg220_1, 19600, stream=raw_stream0)
            del arg217_1
            del arg218_1
            del arg219_1
            del arg220_1
            del buf100
            assert_size_stride(arg221_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129], Original ATen: [aten.convolution]
            buf102 = extern_kernels.convolution(buf101, arg221_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf102, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg221_1
            assert_size_stride_grouped((arg222_1, arg223_1, arg224_1, arg225_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf103 = buf102; del buf102  # reuse
            # Topologically Sorted Source Nodes: [input_130, input_131], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf103, arg222_1, arg223_1, arg224_1, arg225_1, 19600, stream=raw_stream0)
            del arg222_1
            del arg223_1
            del arg224_1
            del arg225_1
            assert_size_stride(arg226_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf104 = buf97; del buf97  # reuse
            # Topologically Sorted Source Nodes: [input_130, input_131, input_132], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg226_1, buf104, 6400, 9, stream=raw_stream0)
            del arg226_1
            # Topologically Sorted Source Nodes: [input_130, input_131, input_132], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf105 = extern_kernels.convolution(buf103, buf104, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf105, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf103
            assert_size_stride_grouped((arg227_1, arg228_1, arg229_1, arg230_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf106 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_133, input_134], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf106, arg227_1, arg228_1, arg229_1, arg230_1, 19600, stream=raw_stream0)
            del arg227_1
            del arg228_1
            del arg229_1
            del arg230_1
            assert_size_stride(arg231_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_133, input_134, input_135], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf107 = extern_kernels.convolution(buf106, arg231_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf107, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg231_1
            del buf106
            assert_size_stride_grouped((arg232_1, arg233_1, arg234_1, arg235_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf108 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [input_136, x_13, input_137], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf108, buf107, arg232_1, arg233_1, arg234_1, arg235_1, 19600, stream=raw_stream0)
            del arg232_1
            del arg233_1
            del arg234_1
            del arg235_1
            del buf107
            assert_size_stride(arg236_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138], Original ATen: [aten.convolution]
            buf109 = extern_kernels.convolution(buf108, arg236_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf109, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg236_1
            assert_size_stride_grouped((arg237_1, arg238_1, arg239_1, arg240_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf110 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [input_139, input_140], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf110, arg237_1, arg238_1, arg239_1, arg240_1, 19600, stream=raw_stream0)
            del arg237_1
            del arg238_1
            del arg239_1
            del arg240_1
            assert_size_stride(arg241_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf111 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [input_139, input_140, input_141], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg241_1, buf111, 6400, 9, stream=raw_stream0)
            del arg241_1
            # Topologically Sorted Source Nodes: [input_139, input_140, input_141], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf112 = extern_kernels.convolution(buf110, buf111, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf112, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf110
            assert_size_stride_grouped((arg242_1, arg243_1, arg244_1, arg245_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf113 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [input_142, input_143], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf113, arg242_1, arg243_1, arg244_1, arg245_1, 19600, stream=raw_stream0)
            del arg242_1
            del arg243_1
            del arg244_1
            del arg245_1
            assert_size_stride(arg246_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_142, input_143, input_144], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf114 = extern_kernels.convolution(buf113, arg246_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf114, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg246_1
            del buf113
            assert_size_stride_grouped((arg247_1, arg248_1, arg249_1, arg250_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf115 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_145, x_14, input_146], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf115, buf114, arg247_1, arg248_1, arg249_1, arg250_1, 19600, stream=raw_stream0)
            del arg247_1
            del arg248_1
            del arg249_1
            del arg250_1
            del buf114
            assert_size_stride(arg251_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_147], Original ATen: [aten.convolution]
            buf116 = extern_kernels.convolution(buf115, arg251_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf116, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg251_1
            assert_size_stride_grouped((arg252_1, arg253_1, arg254_1, arg255_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf117 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [input_148, input_149], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf117, arg252_1, arg253_1, arg254_1, arg255_1, 19600, stream=raw_stream0)
            del arg252_1
            del arg253_1
            del arg254_1
            del arg255_1
            assert_size_stride(arg256_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf118 = buf111; del buf111  # reuse
            # Topologically Sorted Source Nodes: [input_148, input_149, input_150], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg256_1, buf118, 6400, 9, stream=raw_stream0)
            del arg256_1
            # Topologically Sorted Source Nodes: [input_148, input_149, input_150], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf119 = extern_kernels.convolution(buf117, buf118, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf119, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf117
            assert_size_stride_grouped((arg257_1, arg258_1, arg259_1, arg260_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf120 = buf119; del buf119  # reuse
            # Topologically Sorted Source Nodes: [input_151, input_152], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf120, arg257_1, arg258_1, arg259_1, arg260_1, 19600, stream=raw_stream0)
            del arg257_1
            del arg258_1
            del arg259_1
            del arg260_1
            assert_size_stride(arg261_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_151, input_152, input_153], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf121 = extern_kernels.convolution(buf120, arg261_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf121, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg261_1
            del buf120
            assert_size_stride_grouped((arg262_1, arg263_1, arg264_1, arg265_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf122 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_154, x_15, input_155], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf122, buf121, arg262_1, arg263_1, arg264_1, arg265_1, 19600, stream=raw_stream0)
            del arg262_1
            del arg263_1
            del arg264_1
            del arg265_1
            del buf121
            assert_size_stride(arg266_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_156], Original ATen: [aten.convolution]
            buf123 = extern_kernels.convolution(buf122, arg266_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf123, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg266_1
            assert_size_stride_grouped((arg267_1, arg268_1, arg269_1, arg270_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf124 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_157, input_158], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf124, arg267_1, arg268_1, arg269_1, arg270_1, 19600, stream=raw_stream0)
            del arg267_1
            del arg268_1
            del arg269_1
            del arg270_1
            assert_size_stride(arg271_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf125 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [input_157, input_158, input_159], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg271_1, buf125, 6400, 9, stream=raw_stream0)
            del arg271_1
            # Topologically Sorted Source Nodes: [input_157, input_158, input_159], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf126 = extern_kernels.convolution(buf124, buf125, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf126, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf124
            assert_size_stride_grouped((arg272_1, arg273_1, arg274_1, arg275_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf127 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [input_160, input_161], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf127, arg272_1, arg273_1, arg274_1, arg275_1, 19600, stream=raw_stream0)
            del arg272_1
            del arg273_1
            del arg274_1
            del arg275_1
            assert_size_stride(arg276_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_160, input_161, input_162], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg276_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf128, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg276_1
            del buf127
            assert_size_stride_grouped((arg277_1, arg278_1, arg279_1, arg280_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf129 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_163, x_16, input_164], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf129, buf128, arg277_1, arg278_1, arg279_1, arg280_1, 19600, stream=raw_stream0)
            del arg277_1
            del arg278_1
            del arg279_1
            del arg280_1
            del buf128
            assert_size_stride(arg281_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_165], Original ATen: [aten.convolution]
            buf130 = extern_kernels.convolution(buf129, arg281_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf130, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg281_1
            assert_size_stride_grouped((arg282_1, arg283_1, arg284_1, arg285_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf131 = buf130; del buf130  # reuse
            # Topologically Sorted Source Nodes: [input_166, input_167], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf131, arg282_1, arg283_1, arg284_1, arg285_1, 19600, stream=raw_stream0)
            del arg282_1
            del arg283_1
            del arg284_1
            del arg285_1
            assert_size_stride(arg286_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf132 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [input_166, input_167, input_168], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg286_1, buf132, 6400, 9, stream=raw_stream0)
            del arg286_1
            # Topologically Sorted Source Nodes: [input_166, input_167, input_168], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf133 = extern_kernels.convolution(buf131, buf132, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf133, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf131
            assert_size_stride_grouped((arg287_1, arg288_1, arg289_1, arg290_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf134 = buf133; del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_169, input_170], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf134, arg287_1, arg288_1, arg289_1, arg290_1, 19600, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg290_1
            assert_size_stride(arg291_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_169, input_170, input_171], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf135 = extern_kernels.convolution(buf134, arg291_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf135, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg291_1
            del buf134
            assert_size_stride_grouped((arg292_1, arg293_1, arg294_1, arg295_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf136 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_172, x_17, input_173], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf136, buf135, arg292_1, arg293_1, arg294_1, arg295_1, 19600, stream=raw_stream0)
            del arg292_1
            del arg293_1
            del arg294_1
            del arg295_1
            del buf135
            assert_size_stride(arg296_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_174], Original ATen: [aten.convolution]
            buf137 = extern_kernels.convolution(buf136, arg296_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf137, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg296_1
            assert_size_stride_grouped((arg297_1, arg298_1, arg299_1, arg300_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf138 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [input_175, input_176], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf138, arg297_1, arg298_1, arg299_1, arg300_1, 19600, stream=raw_stream0)
            del arg297_1
            del arg298_1
            del arg299_1
            del arg300_1
            assert_size_stride(arg301_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf139 = buf132; del buf132  # reuse
            # Topologically Sorted Source Nodes: [input_175, input_176, input_177], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg301_1, buf139, 6400, 9, stream=raw_stream0)
            del arg301_1
            # Topologically Sorted Source Nodes: [input_175, input_176, input_177], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf140 = extern_kernels.convolution(buf138, buf139, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf140, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf138
            assert_size_stride_grouped((arg302_1, arg303_1, arg304_1, arg305_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf141 = buf140; del buf140  # reuse
            # Topologically Sorted Source Nodes: [input_178, input_179], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf141, arg302_1, arg303_1, arg304_1, arg305_1, 19600, stream=raw_stream0)
            del arg302_1
            del arg303_1
            del arg304_1
            del arg305_1
            assert_size_stride(arg306_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_178, input_179, input_180], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf142 = extern_kernels.convolution(buf141, arg306_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf142, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg306_1
            del buf141
            assert_size_stride_grouped((arg307_1, arg308_1, arg309_1, arg310_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf143 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [input_181, x_18, input_182], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf143, buf142, arg307_1, arg308_1, arg309_1, arg310_1, 19600, stream=raw_stream0)
            del arg307_1
            del arg308_1
            del arg309_1
            del arg310_1
            del buf142
            assert_size_stride(arg311_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_183], Original ATen: [aten.convolution]
            buf144 = extern_kernels.convolution(buf143, arg311_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf144, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg311_1
            assert_size_stride_grouped((arg312_1, arg313_1, arg314_1, arg315_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf145 = buf144; del buf144  # reuse
            # Topologically Sorted Source Nodes: [input_184, input_185], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf145, arg312_1, arg313_1, arg314_1, arg315_1, 19600, stream=raw_stream0)
            del arg312_1
            del arg313_1
            del arg314_1
            del arg315_1
            assert_size_stride(arg316_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf146 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [input_184, input_185, input_186], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg316_1, buf146, 6400, 9, stream=raw_stream0)
            del arg316_1
            # Topologically Sorted Source Nodes: [input_184, input_185, input_186], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf147 = extern_kernels.convolution(buf145, buf146, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf147, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf145
            assert_size_stride_grouped((arg317_1, arg318_1, arg319_1, arg320_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf148 = buf147; del buf147  # reuse
            # Topologically Sorted Source Nodes: [input_187, input_188], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf148, arg317_1, arg318_1, arg319_1, arg320_1, 19600, stream=raw_stream0)
            del arg317_1
            del arg318_1
            del arg319_1
            del arg320_1
            assert_size_stride(arg321_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_187, input_188, input_189], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf149 = extern_kernels.convolution(buf148, arg321_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf149, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg321_1
            del buf148
            assert_size_stride_grouped((arg322_1, arg323_1, arg324_1, arg325_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf150 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [input_190, x_19, input_191], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf150, buf149, arg322_1, arg323_1, arg324_1, arg325_1, 19600, stream=raw_stream0)
            del arg322_1
            del arg323_1
            del arg324_1
            del arg325_1
            del buf149
            assert_size_stride(arg326_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_192], Original ATen: [aten.convolution]
            buf151 = extern_kernels.convolution(buf150, arg326_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf151, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg326_1
            assert_size_stride_grouped((arg327_1, arg328_1, arg329_1, arg330_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf152 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [input_193, input_194], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf152, arg327_1, arg328_1, arg329_1, arg330_1, 19600, stream=raw_stream0)
            del arg327_1
            del arg328_1
            del arg329_1
            del arg330_1
            assert_size_stride(arg331_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf153 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [input_193, input_194, input_195], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg331_1, buf153, 6400, 9, stream=raw_stream0)
            del arg331_1
            # Topologically Sorted Source Nodes: [input_193, input_194, input_195], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf154 = extern_kernels.convolution(buf152, buf153, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf154, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf152
            assert_size_stride_grouped((arg332_1, arg333_1, arg334_1, arg335_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf155 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [input_196, input_197], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf155, arg332_1, arg333_1, arg334_1, arg335_1, 19600, stream=raw_stream0)
            del arg332_1
            del arg333_1
            del arg334_1
            del arg335_1
            assert_size_stride(arg336_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_196, input_197, input_198], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf156 = extern_kernels.convolution(buf155, arg336_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf156, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg336_1
            del buf155
            assert_size_stride_grouped((arg337_1, arg338_1, arg339_1, arg340_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf157 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [input_199, x_20, input_200], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_relu_19.run(buf157, buf156, arg337_1, arg338_1, arg339_1, arg340_1, 19600, stream=raw_stream0)
            del arg337_1
            del arg338_1
            del arg339_1
            del arg340_1
            del buf156
            assert_size_stride(arg341_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_201], Original ATen: [aten.convolution]
            buf158 = extern_kernels.convolution(buf157, arg341_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf158, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg341_1
            assert_size_stride_grouped((arg342_1, arg343_1, arg344_1, arg345_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf159 = buf158; del buf158  # reuse
            # Topologically Sorted Source Nodes: [input_202, input_203], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf159, arg342_1, arg343_1, arg344_1, arg345_1, 19600, stream=raw_stream0)
            del arg342_1
            del arg343_1
            del arg344_1
            del arg345_1
            assert_size_stride(arg346_1, (400, 16, 3, 3), (144, 9, 3, 1), 'input')
            buf160 = buf153; del buf153  # reuse
            # Topologically Sorted Source Nodes: [input_202, input_203, input_204], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_convolution_relu_16.run(arg346_1, buf160, 6400, 9, stream=raw_stream0)
            del arg346_1
            # Topologically Sorted Source Nodes: [input_202, input_203, input_204], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf161 = extern_kernels.convolution(buf159, buf160, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=25, bias=None)
            assert_tensor_metadata(buf161, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del buf159
            del buf160
            assert_size_stride_grouped((arg347_1, arg348_1, arg349_1, arg350_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf162 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [input_205, input_206], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_relu_17.run(buf162, arg347_1, arg348_1, arg349_1, arg350_1, 19600, stream=raw_stream0)
            del arg347_1
            del arg348_1
            del arg349_1
            del arg350_1
            assert_size_stride(arg351_1, (400, 400, 1, 1), (400, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_205, input_206, input_207], Original ATen: [aten._native_batch_norm_legit_no_training, aten.relu, aten.convolution]
            buf163 = extern_kernels.convolution(buf162, arg351_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf163, (1, 400, 7, 7), (19600, 1, 2800, 400), torch.float32, 'torch.ops.aten.convolution.default')
            del arg351_1
            del buf162
            assert_size_stride_grouped((arg352_1, arg353_1, arg354_1, arg355_1), ((400, ), (400, ), (400, ), (400, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf164 = empty_strided_cuda((1, 400, 1, 1), (400, 1, 400, 400), torch.float32)
            buf165 = buf164; del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_208, x_21, input_209, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_add_mean_relu_20.run(buf165, buf157, buf163, arg352_1, arg353_1, arg354_1, arg355_1, 400, 49, stream=raw_stream0)
            del arg352_1
            del arg353_1
            del arg354_1
            del arg355_1
            del buf157
            del buf163
            assert_size_stride_grouped((arg357_1, arg356_1), ((1000, ), (1000, 400)), ((1, ), (400, 1)), 'input')
            buf166 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_208, x_21, input_209, x_22, x_23, x_24], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.relu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg357_1, reinterpret_tensor(buf165, (1, 400), (0, 1), 0), reinterpret_tensor(arg356_1, (400, 1000), (1, 400), 0), alpha=1, beta=1, out=buf166)
            del arg356_1
            del arg357_1
            del buf165
        return (buf166, )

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
    arg6_1 = rand_strided((32, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((32, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((32, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((32, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((64, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((64, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((64, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((64, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((160, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((160, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((160, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((160, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((400, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((400, 160, 1, 1), (160, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg312_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg313_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg314_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg315_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg316_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg317_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg318_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg319_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg320_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg321_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg322_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg323_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg324_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg325_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg326_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg327_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg328_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg329_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg330_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg331_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg332_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg333_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg334_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg335_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg336_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg337_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg338_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg339_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg340_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg341_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg342_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg343_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg344_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg345_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg346_1 = rand_strided((400, 16, 3, 3), (144, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg347_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg348_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg349_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg350_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg351_1 = rand_strided((400, 400, 1, 1), (400, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg352_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg353_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg354_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg355_1 = rand_strided((400, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg356_1 = rand_strided((1000, 400), (400, 1), device='cuda:0', dtype=torch.float32)
    arg357_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1, arg312_1, arg313_1, arg314_1, arg315_1, arg316_1, arg317_1, arg318_1, arg319_1, arg320_1, arg321_1, arg322_1, arg323_1, arg324_1, arg325_1, arg326_1, arg327_1, arg328_1, arg329_1, arg330_1, arg331_1, arg332_1, arg333_1, arg334_1, arg335_1, arg336_1, arg337_1, arg338_1, arg339_1, arg340_1, arg341_1, arg342_1, arg343_1, arg344_1, arg345_1, arg346_1, arg347_1, arg348_1, arg349_1, arg350_1, arg351_1, arg352_1, arg353_1, arg354_1, arg355_1, arg356_1, arg357_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

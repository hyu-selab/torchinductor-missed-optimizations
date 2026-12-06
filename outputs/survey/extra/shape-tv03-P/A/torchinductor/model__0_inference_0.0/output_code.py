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


# kernel path: /workspace/work/survey/cache/mo/cmojdyinjqv47eeswqkafvhqq2adjdv7ittvw7vbc3dwpo5xm47k.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg1_1 : Tensor "f32[4, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf0
triton_poi_fused_convolution_0 = async_compile.triton('triton_poi_fused_convolution_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16, 'x': 65536}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 4816896, 'x': 2408448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 12
    xnumel = 50176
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
    tmp0 = tl.load(in_ptr0 + (x2 + 50176*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 150528*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/om/comh6nx5sdep7emqpx6vaqrmyjejl6jaxpo6cezcsu64e5ec65wz.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[32, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/26/c26h7uzmkmkx626y5l6inw3wsejz67iqrot3spogv6gnn5qnimoi.py
# Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_2 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   input_3 => add_2, div, exp, neg
# Graph fragment:
#   %convolution : Tensor "f32[4, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_1 : Tensor "f32[4, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=add_1]
#   %unsqueeze : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %neg : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_1,), kwargs = {})
#   %exp : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_2 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, %add_2), kwargs = {})
#   return %add_1,%div
triton_poi_fused__native_batch_norm_legit_no_training_silu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 19268096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1605632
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6i/c6id37v6jh5mxogoxge6fbact37qrw6mcrfcprjd3zab2s5cze3b.py
# Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_5 => add_3, add_4, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
# Graph fragment:
#   %convolution_1 : Tensor "f32[4, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_4 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   return %add_4
triton_poi_fused__native_batch_norm_legit_no_training_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 19268096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1605632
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zd/czdwjtllmvg7basjqrmomn4v5uwlj6p77ynrqyxaaiguvlhdgmcz.py
# Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
# Graph fragment:
#   %add_4 : Tensor "f32[4, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=add_4]
#   %neg_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   return %buf7
triton_red_fused_mean_silu_4 = async_compile.triton('triton_red_fused_mean_silu_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 6522880, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_4(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 12544
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 32)
    x1 = xindex // 32
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 32*r0_2 + 4096*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ph/cphmopchy7oxbsr74c6mygois6bks76pm65nfwvtxeopzjfc7omb.py
# Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
# Graph fragment:
#   %buf7 : Tensor "f32[4, 32, 1, 1, 98][3136, 1, 12544, 12544, 32]cuda:0" = PlaceHolder[target=buf7]
#   %buf8 : Tensor "f32[4, 32, 1, 1][32, 1, 128, 128]cuda:0" = PlaceHolder[target=buf8]
#   %neg_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   return %buf8,%mean
triton_red_fused_mean_silu_5 = async_compile.triton('triton_red_fused_mean_silu_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 51200, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_5(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 128
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 32)
    x1 = xindex // 32
    _tmp2 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 32*r0_2 + 3136*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp3 = _tmp2 + tmp1
        _tmp2 = tl.where(r0_mask & xmask, tmp3, _tmp2)
    tmp2 = tl.sum(_tmp2, 1)[:, None]
    tmp4 = tl.full([1, 1], 12544.0, tl.float32)
    tmp5 = (tmp2 / tmp4)
    tl.store(in_out_ptr0 + (x3), tmp5, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uv/cuvelghmxwywbozfddxe6ssd3gx5qkg7v7eflirdeoshky7ft4b2.py
# Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_6 => add_5, div_1, exp_1, neg_1
#   scale => mean
#   scale_1 => convolution_2
#   scale_2 => add_6, div_2, exp_2, neg_2
# Graph fragment:
#   %buf10 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0" = PlaceHolder[target=buf10]
#   %arg12_1 : Tensor "f32[8][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %neg_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   %convolution_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_2,), kwargs = {})
#   %exp_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_6 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_2, 1), kwargs = {})
#   %div_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_2, %add_6), kwargs = {})
#   return %div_2
triton_poi_fused_convolution_mean_silu_6 = async_compile.triton('triton_poi_fused_convolution_mean_silu_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_6(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 8)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xf/cxf3qdwbkn4enpbsr22ckithl4h5jtqr27p7e4zhj5vxded2uhby.py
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
#   %buf12 : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0" = PlaceHolder[target=buf12]
#   %arg14_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %add_4 : Tensor "f32[4, 32, 112, 112][401408, 1, 3584, 32]cuda:0" = PlaceHolder[target=add_4]
#   %neg_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   %mean : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_1, [-1, -2], True), kwargs = {})
#   %convolution_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean, %arg11_1, %arg12_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_2,), kwargs = {})
#   %exp_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_6 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_2, 1), kwargs = {})
#   %div_2 : Tensor "f32[4, 8, 1, 1][8, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_2, %add_6), kwargs = {})
#   %convolution_3 : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_2, %arg13_1, %arg14_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid : Tensor "f32[4, 32, 1, 1][32, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_3,), kwargs = {})
#   %mul_4 : Tensor "f32[4, 32, 112, 112][401408, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid, %div_1), kwargs = {})
#   return %mul_4
triton_poi_fused_convolution_mean_mul_sigmoid_silu_7 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 19268224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_7(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1605632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 32)
    x2 = xindex // 401408
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dz/cdzzv5y36oykjl5rsm5flfxaiag5ktwdpqvuyn5kaeoefe2bswln.py
# Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_9 => add_7, add_8, mul_5, mul_6, rsqrt_2, sub_2, unsqueeze_16, unsqueeze_17, unsqueeze_18, unsqueeze_19, unsqueeze_20, unsqueeze_21, unsqueeze_22, unsqueeze_23
# Graph fragment:
#   %convolution_4 : Tensor "f32[4, 16, 112, 112][200704, 1, 1792, 16]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg16_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %arg17_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %unsqueeze_16 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg16_1, -1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, -1), kwargs = {})
#   %sub_2 : Tensor "f32[4, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_17), kwargs = {})
#   %add_7 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg17_1, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %unsqueeze_18 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_2, -1), kwargs = {})
#   %unsqueeze_19 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_18, -1), kwargs = {})
#   %mul_5 : Tensor "f32[4, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %unsqueeze_19), kwargs = {})
#   %unsqueeze_20 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg18_1, -1), kwargs = {})
#   %unsqueeze_21 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_20, -1), kwargs = {})
#   %mul_6 : Tensor "f32[4, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %unsqueeze_21), kwargs = {})
#   %unsqueeze_22 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_23 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_22, -1), kwargs = {})
#   %add_8 : Tensor "f32[4, 16, 112, 112][200704, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %unsqueeze_23), kwargs = {})
#   return %add_8
triton_poi_fused__native_batch_norm_legit_no_training_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 9634048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 802816
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 16)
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


# kernel path: /workspace/work/survey/cache/2k/c2k5j2n3xoe3ud7iqaneehlyznidxpakzykg6ohjz2fnb7qxf7vw.py
# Topologically Sorted Source Nodes: [input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_11 => add_10, add_9, mul_7, mul_8, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   input_12 => add_11, div_3, exp_3, neg_3
# Graph fragment:
#   %convolution_5 : Tensor "f32[4, 96, 112, 112][1204224, 1, 10752, 96]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg21_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %arg22_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %add_10 : Tensor "f32[4, 96, 112, 112][1204224, 1, 10752, 96]cuda:0" = PlaceHolder[target=add_10]
#   %unsqueeze_24 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg21_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_25), kwargs = {})
#   %add_9 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg22_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_9,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_7 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg23_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_8 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_10 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %unsqueeze_31), kwargs = {})
#   %neg_3 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_10,), kwargs = {})
#   %exp_3 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_11 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[4, 96, 112, 112][1204224, 12544, 112, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_10, %add_11), kwargs = {})
#   return %add_10,%div_3
triton_poi_fused__native_batch_norm_legit_no_training_silu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8388608}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 57804288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 4816896
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 96)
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


# kernel path: /workspace/work/survey/cache/fe/cfepb4zaxpudeyz6k4maam2wjse4pkd2n4drrygu6yyreixcsx7j.py
# Topologically Sorted Source Nodes: [input_14], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_14 => add_12, add_13, mul_10, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
# Graph fragment:
#   %convolution_6 : Tensor "f32[4, 96, 56, 56][301056, 1, 5376, 96]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg26_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %arg27_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %unsqueeze_32 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg26_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_33), kwargs = {})
#   %add_12 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg27_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_9 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg28_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_10 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_13 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %unsqueeze_39), kwargs = {})
#   return %add_13
triton_poi_fused__native_batch_norm_legit_no_training_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 14452224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1204224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 96)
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


# kernel path: /workspace/work/survey/cache/47/c47cdxeijdyqmmj3elx3i5oavgvescancpxe4uc23qt4ozoyyfjg.py
# Topologically Sorted Source Nodes: [input_15, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_15 => add_14, div_4, exp_4, neg_4
#   scale_5 => mean_1
# Graph fragment:
#   %add_13 : Tensor "f32[4, 96, 56, 56][301056, 1, 5376, 96]cuda:0" = PlaceHolder[target=add_13]
#   %neg_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_13,), kwargs = {})
#   %exp_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_14 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_13, %add_14), kwargs = {})
#   %mean_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_4, [-1, -2], True), kwargs = {})
#   return %buf21
triton_red_fused_mean_silu_11 = async_compile.triton('triton_red_fused_mean_silu_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 4893696, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_11(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 9600
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = ((xindex // 96) % 25)
    x0 = (xindex % 96)
    x2 = xindex // 2400
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x4 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = (r0_3 + 126*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 96*(((r0_3 + 126*x1) % 3136)) + 301056*x2), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr0 + (x4), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jx/cjxvu4dvdtfcyifb4n5rpnw3ndtzmmyapxswjxdv5psd764j5snt.py
# Topologically Sorted Source Nodes: [input_15, scale_5], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_15 => add_14, div_4, exp_4, neg_4
#   scale_5 => mean_1
# Graph fragment:
#   %buf21 : Tensor "f32[4, 96, 1, 1, 25][2400, 1, 9600, 9600, 96]cuda:0" = PlaceHolder[target=buf21]
#   %buf22 : Tensor "f32[4, 96, 1, 1][96, 1, 384, 384]cuda:0" = PlaceHolder[target=buf22]
#   %neg_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_13,), kwargs = {})
#   %exp_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_14 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_13, %add_14), kwargs = {})
#   %mean_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_4, [-1, -2], True), kwargs = {})
#   return %buf22,%mean_1
triton_per_fused_mean_silu_12 = async_compile.triton('triton_per_fused_mean_silu_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 41472, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_12(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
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
    r0_2 = r0_index
    x0 = (xindex % 96)
    x1 = xindex // 96
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 96*r0_2 + 2400*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 3136.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wy/cwydfpycob63qkiamltbiogkulja4h67dvroajko5fl4pys4oihf.py
# Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_15 => add_14, div_4, exp_4, neg_4
#   scale_5 => mean_1
#   scale_6 => convolution_7
#   scale_7 => add_15, div_5, exp_5, neg_5
# Graph fragment:
#   %buf24 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0" = PlaceHolder[target=buf24]
#   %arg31_1 : Tensor "f32[4][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %neg_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_13,), kwargs = {})
#   %exp_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_14 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_13, %add_14), kwargs = {})
#   %mean_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_4, [-1, -2], True), kwargs = {})
#   %convolution_7 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg30_1, %arg31_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_7,), kwargs = {})
#   %exp_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_15 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_7, %add_15), kwargs = {})
#   return %div_5
triton_poi_fused_convolution_mean_silu_13 = async_compile.triton('triton_poi_fused_convolution_mean_silu_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 208}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_13(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 4)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yn/cyni4i4bbdkvnl7sajmcu2bga33kcu353anvdliq43s4foqtx2hm.py
# Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7, scale_8, scale_9, input_16], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_15 => add_14, div_4, exp_4, neg_4
#   input_16 => mul_11
#   scale_5 => mean_1
#   scale_6 => convolution_7
#   scale_7 => add_15, div_5, exp_5, neg_5
#   scale_8 => convolution_8
#   scale_9 => sigmoid_1
# Graph fragment:
#   %buf26 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0" = PlaceHolder[target=buf26]
#   %arg33_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_13 : Tensor "f32[4, 96, 56, 56][301056, 1, 5376, 96]cuda:0" = PlaceHolder[target=add_13]
#   %neg_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_13,), kwargs = {})
#   %exp_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_14 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_13, %add_14), kwargs = {})
#   %mean_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_4, [-1, -2], True), kwargs = {})
#   %convolution_7 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_1, %arg30_1, %arg31_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_7,), kwargs = {})
#   %exp_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_15 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[4, 4, 1, 1][4, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_7, %add_15), kwargs = {})
#   %convolution_8 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_5, %arg32_1, %arg33_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_1 : Tensor "f32[4, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_8,), kwargs = {})
#   %mul_11 : Tensor "f32[4, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_1, %div_4), kwargs = {})
#   return %mul_11
triton_poi_fused_convolution_mean_mul_sigmoid_silu_14 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 14452608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_14(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1204224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 96)
    x2 = xindex // 301056
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 96*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dc/cdckvhwllv5pqcykawp66iv4llvn2dcsyalzsxse5duhs45n66pw.py
# Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_18 => add_16, add_17, mul_12, mul_13, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
# Graph fragment:
#   %convolution_9 : Tensor "f32[4, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg35_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %arg36_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %unsqueeze_40 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_41), kwargs = {})
#   %add_16 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg36_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_12 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_13 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg38_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_17 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_47), kwargs = {})
#   return %add_17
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3613056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/md/cmdbuoxtnbmr4ch7mi7p6u223aelk2d44b6q6a4aqwszeebx2apm.py
# Topologically Sorted Source Nodes: [input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_20 => add_18, add_19, mul_14, mul_15, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
#   input_21 => add_20, div_6, exp_6, neg_6
# Graph fragment:
#   %convolution_10 : Tensor "f32[4, 144, 56, 56][451584, 1, 8064, 144]cuda:0" = PlaceHolder[target=convolution_10]
#   %arg40_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %arg41_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %arg43_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %add_19 : Tensor "f32[4, 144, 56, 56][451584, 1, 8064, 144]cuda:0" = PlaceHolder[target=add_19]
#   %unsqueeze_48 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_10, %unsqueeze_49), kwargs = {})
#   %add_18 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg41_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_14 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg42_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_15 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg43_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_19 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_55), kwargs = {})
#   %neg_6 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_19,), kwargs = {})
#   %exp_6 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_6,), kwargs = {})
#   %add_20 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_6, 1), kwargs = {})
#   %div_6 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_19, %add_20), kwargs = {})
#   return %add_19,%div_6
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 21678336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1806336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 144)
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


# kernel path: /workspace/work/survey/cache/tv/ctvobn3vre45cgungkq57o6ryzqwmxrz6y67ranl6gnfj7wfetdm.py
# Topologically Sorted Source Nodes: [input_23], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_23 => add_21, add_22, mul_16, mul_17, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
# Graph fragment:
#   %convolution_11 : Tensor "f32[4, 144, 56, 56][451584, 1, 8064, 144]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg45_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %arg47_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %arg48_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %unsqueeze_56 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg45_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_57), kwargs = {})
#   %add_21 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg46_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_16 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg47_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_17 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg48_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_22 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %unsqueeze_63), kwargs = {})
#   return %add_22
triton_poi_fused__native_batch_norm_legit_no_training_17 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 21678336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1806336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 144)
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


# kernel path: /workspace/work/survey/cache/dq/cdqbvgyxk7piednw3sf4ib5l4nar3najf7yhba5y4c2vjzd4dnq5.py
# Topologically Sorted Source Nodes: [input_24, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_24 => add_23, div_7, exp_7, neg_7
#   scale_10 => mean_2
# Graph fragment:
#   %add_22 : Tensor "f32[4, 144, 56, 56][451584, 1, 8064, 144]cuda:0" = PlaceHolder[target=add_22]
#   %neg_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_22,), kwargs = {})
#   %exp_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_23 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_22, %add_23), kwargs = {})
#   %mean_2 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_7, [-1, -2], True), kwargs = {})
#   return %buf35
triton_red_fused_mean_silu_18 = async_compile.triton('triton_red_fused_mean_silu_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 16384, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 7340544, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_18(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 14400
    r0_numel = 126
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = ((xindex // 144) % 25)
    x0 = (xindex % 144)
    x2 = xindex // 3600
    _tmp12 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x4 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = (r0_3 + 126*x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 3136, tl.int32)
        tmp2 = tmp0 < tmp1
        tmp3 = tl.load(in_ptr0 + (x0 + 144*(((r0_3 + 126*x1) % 3136)) + 451584*x2), r0_mask & tmp2 & xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr0 + (x4), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p6/cp6f6ytj5gpu2ebnct6esnvb353pr6ycgu7i2thoqz2nrpne37f2.py
# Topologically Sorted Source Nodes: [input_24, scale_10], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_24 => add_23, div_7, exp_7, neg_7
#   scale_10 => mean_2
# Graph fragment:
#   %buf35 : Tensor "f32[4, 144, 1, 1, 25][3600, 1, 14400, 14400, 144]cuda:0" = PlaceHolder[target=buf35]
#   %buf36 : Tensor "f32[4, 144, 1, 1][144, 1, 576, 576]cuda:0" = PlaceHolder[target=buf36]
#   %neg_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_22,), kwargs = {})
#   %exp_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_23 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_22, %add_23), kwargs = {})
#   %mean_2 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_7, [-1, -2], True), kwargs = {})
#   return %buf36,%mean_2
triton_per_fused_mean_silu_19 = async_compile.triton('triton_per_fused_mean_silu_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 32},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 62208, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_19(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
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
    r0_2 = r0_index
    x0 = (xindex % 144)
    x1 = xindex // 144
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_2 + 3600*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 3136.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sk/cskwjx22jgy4oqwcc5n5nreohbfozwg6v5gxurnm3aqql5kejqvx.py
# Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_24 => add_23, div_7, exp_7, neg_7
#   scale_10 => mean_2
#   scale_11 => convolution_12
#   scale_12 => add_24, div_8, exp_8, neg_8
# Graph fragment:
#   %buf38 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0" = PlaceHolder[target=buf38]
#   %arg50_1 : Tensor "f32[6][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %neg_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_22,), kwargs = {})
#   %exp_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_23 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_22, %add_23), kwargs = {})
#   %mean_2 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_7, [-1, -2], True), kwargs = {})
#   %convolution_12 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_2, %arg49_1, %arg50_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_12,), kwargs = {})
#   %exp_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_8,), kwargs = {})
#   %add_24 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_8, 1), kwargs = {})
#   %div_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_12, %add_24), kwargs = {})
#   return %div_8
triton_poi_fused_convolution_mean_silu_20 = async_compile.triton('triton_poi_fused_convolution_mean_silu_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_20(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 6)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dx/cdxnva2wisk4ybpjmd7wn27x5x7e3nwj3qwlwwwwajk3tf7xneop.py
# Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12, scale_13, scale_14, input_25], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_24 => add_23, div_7, exp_7, neg_7
#   input_25 => mul_18
#   scale_10 => mean_2
#   scale_11 => convolution_12
#   scale_12 => add_24, div_8, exp_8, neg_8
#   scale_13 => convolution_13
#   scale_14 => sigmoid_2
# Graph fragment:
#   %buf40 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=buf40]
#   %arg52_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %add_22 : Tensor "f32[4, 144, 56, 56][451584, 1, 8064, 144]cuda:0" = PlaceHolder[target=add_22]
#   %neg_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_22,), kwargs = {})
#   %exp_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_7,), kwargs = {})
#   %add_23 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_7, 1), kwargs = {})
#   %div_7 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_22, %add_23), kwargs = {})
#   %mean_2 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_7, [-1, -2], True), kwargs = {})
#   %convolution_12 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_2, %arg49_1, %arg50_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_12,), kwargs = {})
#   %exp_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_8,), kwargs = {})
#   %add_24 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_8, 1), kwargs = {})
#   %div_8 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_12, %add_24), kwargs = {})
#   %convolution_13 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_8, %arg51_1, %arg52_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_2 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_13,), kwargs = {})
#   %mul_18 : Tensor "f32[4, 144, 56, 56][451584, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_2, %div_7), kwargs = {})
#   return %mul_18
triton_poi_fused_convolution_mean_mul_sigmoid_silu_21 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 21678912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_21(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1806336
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 144)
    x2 = xindex // 451584
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 144*x2), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), None)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o6/co6anvfpte3b3cukoeahkjfhvnyvbkqc44duxt47dfl22vhchiuq.py
# Topologically Sorted Source Nodes: [input_27, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_27 => add_25, add_26, mul_19, mul_20, rsqrt_8, sub_8, unsqueeze_64, unsqueeze_65, unsqueeze_66, unsqueeze_67, unsqueeze_68, unsqueeze_69, unsqueeze_70, unsqueeze_71
#   result => add_27
# Graph fragment:
#   %convolution_14 : Tensor "f32[4, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=convolution_14]
#   %arg54_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg55_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %arg56_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %arg57_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %add_17 : Tensor "f32[4, 24, 56, 56][75264, 1, 1344, 24]cuda:0" = PlaceHolder[target=add_17]
#   %unsqueeze_64 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg54_1, -1), kwargs = {})
#   %unsqueeze_65 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_64, -1), kwargs = {})
#   %sub_8 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_65), kwargs = {})
#   %add_25 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg55_1, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %unsqueeze_66 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_8, -1), kwargs = {})
#   %unsqueeze_67 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_66, -1), kwargs = {})
#   %mul_19 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %unsqueeze_67), kwargs = {})
#   %unsqueeze_68 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg56_1, -1), kwargs = {})
#   %unsqueeze_69 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_68, -1), kwargs = {})
#   %mul_20 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_19, %unsqueeze_69), kwargs = {})
#   %unsqueeze_70 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_71 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_70, -1), kwargs = {})
#   %add_26 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_20, %unsqueeze_71), kwargs = {})
#   %add_27 : Tensor "f32[4, 24, 56, 56][75264, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_26, %add_17), kwargs = {})
#   return %add_27
triton_poi_fused__native_batch_norm_legit_no_training_add_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_22', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/mf/cmfmyalt2fas5gld7fnreqpddq3lehbintx4sfbmcpv34662pqzq.py
# Topologically Sorted Source Nodes: [input_32], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_32 => add_31, add_32, mul_23, mul_24, rsqrt_10, sub_10, unsqueeze_80, unsqueeze_81, unsqueeze_82, unsqueeze_83, unsqueeze_84, unsqueeze_85, unsqueeze_86, unsqueeze_87
# Graph fragment:
#   %convolution_16 : Tensor "f32[4, 144, 28, 28][112896, 1, 4032, 144]cuda:0" = PlaceHolder[target=convolution_16]
#   %arg64_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %arg66_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %arg67_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg67_1]
#   %unsqueeze_80 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_81 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_80, -1), kwargs = {})
#   %sub_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_16, %unsqueeze_81), kwargs = {})
#   %add_31 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg65_1, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[144][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_31,), kwargs = {})
#   %unsqueeze_82 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_10, -1), kwargs = {})
#   %unsqueeze_83 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_82, -1), kwargs = {})
#   %mul_23 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %unsqueeze_83), kwargs = {})
#   %unsqueeze_84 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg66_1, -1), kwargs = {})
#   %unsqueeze_85 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_84, -1), kwargs = {})
#   %mul_24 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_23, %unsqueeze_85), kwargs = {})
#   %unsqueeze_86 : Tensor "f32[144, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg67_1, -1), kwargs = {})
#   %unsqueeze_87 : Tensor "f32[144, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_86, -1), kwargs = {})
#   %add_32 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %unsqueeze_87), kwargs = {})
#   return %add_32
triton_poi_fused__native_batch_norm_legit_no_training_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5421312}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 451584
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


# kernel path: /workspace/work/survey/cache/ul/culdm6zvpp34wpp7cavr46al7xvqkwnyqdhoiwwu5hj2s32mcbnw.py
# Topologically Sorted Source Nodes: [input_33, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_33 => add_33, div_10, exp_10, neg_10
#   scale_15 => mean_3
# Graph fragment:
#   %add_32 : Tensor "f32[4, 144, 28, 28][112896, 1, 4032, 144]cuda:0" = PlaceHolder[target=add_32]
#   %neg_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_32,), kwargs = {})
#   %exp_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_33 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %add_33), kwargs = {})
#   %mean_3 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_10, [-1, -2], True), kwargs = {})
#   return %buf49
triton_red_fused_mean_silu_24 = async_compile.triton('triton_red_fused_mean_silu_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_24', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1838592, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_24(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 4032
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 144)
    x1 = xindex // 144
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_2 + 16128*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j3/cj34xpasikxhjbadpkvbegqdunkgx6l7r6yu3tertykkhyoqy6di.py
# Topologically Sorted Source Nodes: [input_33, scale_15], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_33 => add_33, div_10, exp_10, neg_10
#   scale_15 => mean_3
# Graph fragment:
#   %buf49 : Tensor "f32[4, 144, 1, 1, 7][1008, 1, 4032, 4032, 144]cuda:0" = PlaceHolder[target=buf49]
#   %buf50 : Tensor "f32[4, 144, 1, 1][144, 1, 576, 576]cuda:0" = PlaceHolder[target=buf50]
#   %neg_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_32,), kwargs = {})
#   %exp_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_33 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %add_33), kwargs = {})
#   %mean_3 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_10, [-1, -2], True), kwargs = {})
#   return %buf50,%mean_3
triton_per_fused_mean_silu_25 = async_compile.triton('triton_per_fused_mean_silu_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_25', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 20736, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_25(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 576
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
    r0_2 = r0_index
    x0 = (xindex % 144)
    x1 = xindex // 144
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_2 + 1008*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 784.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dn/cdnc2ht4gwo63arakecff3cvu6qbr2jczdekeixmvkonxtjqykbv.py
# Topologically Sorted Source Nodes: [input_33, scale_15, scale_16, scale_17, scale_18, scale_19, input_34], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_33 => add_33, div_10, exp_10, neg_10
#   input_34 => mul_25
#   scale_15 => mean_3
#   scale_16 => convolution_17
#   scale_17 => add_34, div_11, exp_11, neg_11
#   scale_18 => convolution_18
#   scale_19 => sigmoid_3
# Graph fragment:
#   %buf54 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0" = PlaceHolder[target=buf54]
#   %arg71_1 : Tensor "f32[144][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %add_32 : Tensor "f32[4, 144, 28, 28][112896, 1, 4032, 144]cuda:0" = PlaceHolder[target=add_32]
#   %neg_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_32,), kwargs = {})
#   %exp_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_33 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %add_33), kwargs = {})
#   %mean_3 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_10, [-1, -2], True), kwargs = {})
#   %convolution_17 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_3, %arg68_1, %arg69_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_11 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_17,), kwargs = {})
#   %exp_11 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_11,), kwargs = {})
#   %add_34 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_11, 1), kwargs = {})
#   %div_11 : Tensor "f32[4, 6, 1, 1][6, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_17, %add_34), kwargs = {})
#   %convolution_18 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_11, %arg70_1, %arg71_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_3 : Tensor "f32[4, 144, 1, 1][144, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_18,), kwargs = {})
#   %mul_25 : Tensor "f32[4, 144, 28, 28][112896, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_3, %div_10), kwargs = {})
#   return %mul_25
triton_poi_fused_convolution_mean_mul_sigmoid_silu_26 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 5421888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_26(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 451584
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 144)
    x2 = xindex // 112896
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 144*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/il/cil653qk4j232kgdlgzdnjmnbwmqwvybo3zmmrxxq72cljujyjrf.py
# Topologically Sorted Source Nodes: [input_36], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_36 => add_35, add_36, mul_26, mul_27, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
# Graph fragment:
#   %convolution_19 : Tensor "f32[4, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=convolution_19]
#   %arg73_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %arg74_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %arg75_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %arg76_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg76_1]
#   %unsqueeze_88 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_19, %unsqueeze_89), kwargs = {})
#   %add_35 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg74_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_35,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_26 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg75_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_27 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg76_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_36 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %unsqueeze_95), kwargs = {})
#   return %add_36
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1505920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 125440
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


# kernel path: /workspace/work/survey/cache/7l/c7l5qdt7yqcwp7bimaq3jz4bqdlhdcw7jgbqhfktk4ifkxrneirq.py
# Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_38 => add_37, add_38, mul_28, mul_29, rsqrt_12, sub_12, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99
#   input_39 => add_39, div_12, exp_12, neg_12
# Graph fragment:
#   %convolution_20 : Tensor "f32[4, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=convolution_20]
#   %arg78_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %arg80_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %arg81_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg81_1]
#   %add_38 : Tensor "f32[4, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=add_38]
#   %unsqueeze_96 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg78_1, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %sub_12 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_20, %unsqueeze_97), kwargs = {})
#   %add_37 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg79_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_37,), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_28 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg80_1, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_29 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg81_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %add_38 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_103), kwargs = {})
#   %neg_12 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_38,), kwargs = {})
#   %exp_12 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_12,), kwargs = {})
#   %add_39 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_12, 1), kwargs = {})
#   %div_12 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_38, %add_39), kwargs = {})
#   return %add_38,%div_12
triton_poi_fused__native_batch_norm_legit_no_training_silu_28 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_28', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 9035520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_28(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 752640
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


# kernel path: /workspace/work/survey/cache/fw/cfwsgkn22mssgbsh56th5wrhiz4v6buxsqy34m2phd7sklcwqqm2.py
# Topologically Sorted Source Nodes: [input_41], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_41 => add_40, add_41, mul_30, mul_31, rsqrt_13, sub_13, unsqueeze_104, unsqueeze_105, unsqueeze_106, unsqueeze_107, unsqueeze_108, unsqueeze_109, unsqueeze_110, unsqueeze_111
# Graph fragment:
#   %convolution_21 : Tensor "f32[4, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=convolution_21]
#   %arg83_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg83_1]
#   %arg84_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg84_1]
#   %arg85_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg85_1]
#   %arg86_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg86_1]
#   %unsqueeze_104 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg83_1, -1), kwargs = {})
#   %unsqueeze_105 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_104, -1), kwargs = {})
#   %sub_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %unsqueeze_105), kwargs = {})
#   %add_40 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg84_1, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_40,), kwargs = {})
#   %unsqueeze_106 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_13, -1), kwargs = {})
#   %unsqueeze_107 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_106, -1), kwargs = {})
#   %mul_30 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_13, %unsqueeze_107), kwargs = {})
#   %unsqueeze_108 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, -1), kwargs = {})
#   %unsqueeze_109 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_108, -1), kwargs = {})
#   %mul_31 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %unsqueeze_109), kwargs = {})
#   %unsqueeze_110 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg86_1, -1), kwargs = {})
#   %unsqueeze_111 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_110, -1), kwargs = {})
#   %add_41 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %unsqueeze_111), kwargs = {})
#   return %add_41
triton_poi_fused__native_batch_norm_legit_no_training_29 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 9035520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 752640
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


# kernel path: /workspace/work/survey/cache/ux/cuxvhljbcv23uhuwzwgcgzfjirjzmnvynxctq564rd22pksixksn.py
# Topologically Sorted Source Nodes: [input_42, scale_20], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_42 => add_42, div_13, exp_13, neg_13
#   scale_20 => mean_4
# Graph fragment:
#   %add_41 : Tensor "f32[4, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=add_41]
#   %neg_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_41,), kwargs = {})
#   %exp_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_13,), kwargs = {})
#   %add_42 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_13, 1), kwargs = {})
#   %div_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_41, %add_42), kwargs = {})
#   %mean_4 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   return %buf63
triton_red_fused_mean_silu_30 = async_compile.triton('triton_red_fused_mean_silu_30', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 3064320, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_30(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 6720
    r0_numel = 112
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 240)
    x1 = xindex // 240
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_2 + 26880*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gm/cgmq6xpdw56hcllitjgbr6lsosopsu5tx46jmdssferegf4jydu3.py
# Topologically Sorted Source Nodes: [input_42, scale_20], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_42 => add_42, div_13, exp_13, neg_13
#   scale_20 => mean_4
# Graph fragment:
#   %buf63 : Tensor "f32[4, 240, 1, 1, 7][1680, 1, 6720, 6720, 240]cuda:0" = PlaceHolder[target=buf63]
#   %buf64 : Tensor "f32[4, 240, 1, 1][240, 1, 960, 960]cuda:0" = PlaceHolder[target=buf64]
#   %neg_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_41,), kwargs = {})
#   %exp_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_13,), kwargs = {})
#   %add_42 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_13, 1), kwargs = {})
#   %div_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_41, %add_42), kwargs = {})
#   %mean_4 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   return %buf64,%mean_4
triton_per_fused_mean_silu_31 = async_compile.triton('triton_per_fused_mean_silu_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 34560, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_31(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 960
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
    r0_2 = r0_index
    x0 = (xindex % 240)
    x1 = xindex // 240
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_2 + 1680*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 784.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7b/c7btzmb7ei5ss5ibne2ultnimbsvqlcdlffxiqjpfnu5ary7siwh.py
# Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_42 => add_42, div_13, exp_13, neg_13
#   scale_20 => mean_4
#   scale_21 => convolution_22
#   scale_22 => add_43, div_14, exp_14, neg_14
# Graph fragment:
#   %buf66 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0" = PlaceHolder[target=buf66]
#   %arg88_1 : Tensor "f32[10][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %neg_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_41,), kwargs = {})
#   %exp_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_13,), kwargs = {})
#   %add_42 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_13, 1), kwargs = {})
#   %div_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_41, %add_42), kwargs = {})
#   %mean_4 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   %convolution_22 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_4, %arg87_1, %arg88_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_22,), kwargs = {})
#   %exp_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_14,), kwargs = {})
#   %add_43 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_14, 1), kwargs = {})
#   %div_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_22, %add_43), kwargs = {})
#   return %div_14
triton_poi_fused_convolution_mean_silu_32 = async_compile.triton('triton_poi_fused_convolution_mean_silu_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_32(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 10)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/la/claoorul7mkug5xqohxdsb2tntyprzj3a7b7ec6vu6ncacvdbik2.py
# Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22, scale_23, scale_24, input_43], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_42 => add_42, div_13, exp_13, neg_13
#   input_43 => mul_32
#   scale_20 => mean_4
#   scale_21 => convolution_22
#   scale_22 => add_43, div_14, exp_14, neg_14
#   scale_23 => convolution_23
#   scale_24 => sigmoid_4
# Graph fragment:
#   %buf68 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=buf68]
#   %arg90_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %add_41 : Tensor "f32[4, 240, 28, 28][188160, 1, 6720, 240]cuda:0" = PlaceHolder[target=add_41]
#   %neg_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_41,), kwargs = {})
#   %exp_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_13,), kwargs = {})
#   %add_42 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_13, 1), kwargs = {})
#   %div_13 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_41, %add_42), kwargs = {})
#   %mean_4 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_13, [-1, -2], True), kwargs = {})
#   %convolution_22 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_4, %arg87_1, %arg88_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_22,), kwargs = {})
#   %exp_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_14,), kwargs = {})
#   %add_43 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_14, 1), kwargs = {})
#   %div_14 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_22, %add_43), kwargs = {})
#   %convolution_23 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_14, %arg89_1, %arg90_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_4 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_23,), kwargs = {})
#   %mul_32 : Tensor "f32[4, 240, 28, 28][188160, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_4, %div_13), kwargs = {})
#   return %mul_32
triton_poi_fused_convolution_mean_mul_sigmoid_silu_33 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 9036480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_33(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 752640
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 240)
    x2 = xindex // 188160
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 240*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ak/cakkuduz4tg4ctzclurg6hd3oe42gz4st6ezcr5k3jnwrxlpfqiq.py
# Topologically Sorted Source Nodes: [input_45, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_45 => add_44, add_45, mul_33, mul_34, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   result_1 => add_46
# Graph fragment:
#   %convolution_24 : Tensor "f32[4, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg92_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg92_1]
#   %arg93_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %arg95_1 : Tensor "f32[40][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %add_36 : Tensor "f32[4, 40, 28, 28][31360, 1, 1120, 40]cuda:0" = PlaceHolder[target=add_36]
#   %unsqueeze_112 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg92_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_113), kwargs = {})
#   %add_44 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg93_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[40][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_33 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg94_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_34 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_33, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[40, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg95_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[40, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_45 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_34, %unsqueeze_119), kwargs = {})
#   %add_46 : Tensor "f32[4, 40, 28, 28][31360, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %add_36), kwargs = {})
#   return %add_46
triton_poi_fused__native_batch_norm_legit_no_training_add_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2007680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 125440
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


# kernel path: /workspace/work/survey/cache/x6/cx62u2xtcngu3z2sk7elcegyiepd6e7vw7pd74c4almkpefbdoon.py
# Topologically Sorted Source Nodes: [input_50], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_50 => add_50, add_51, mul_37, mul_38, rsqrt_16, sub_16, unsqueeze_128, unsqueeze_129, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135
# Graph fragment:
#   %convolution_26 : Tensor "f32[4, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=convolution_26]
#   %arg102_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %arg103_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %unsqueeze_128 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg102_1, -1), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, -1), kwargs = {})
#   %sub_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_129), kwargs = {})
#   %add_50 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg103_1, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[240][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_16, -1), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, -1), kwargs = {})
#   %mul_37 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %unsqueeze_131), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg104_1, -1), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_132, -1), kwargs = {})
#   %mul_38 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, %unsqueeze_133), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[240, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg105_1, -1), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[240, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, -1), kwargs = {})
#   %add_51 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_38, %unsqueeze_135), kwargs = {})
#   return %add_51
triton_poi_fused__native_batch_norm_legit_no_training_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2261760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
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


# kernel path: /workspace/work/survey/cache/lm/clmbv7sxon4dv77mmabiradfl6xxdm4zxxbcza7d3hdvzp6qcdd5.py
# Topologically Sorted Source Nodes: [input_51, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_51 => add_52, div_16, exp_16, neg_16
#   scale_25 => mean_5
# Graph fragment:
#   %add_51 : Tensor "f32[4, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=add_51]
#   %neg_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_51,), kwargs = {})
#   %exp_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_52 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_51, %add_52), kwargs = {})
#   %mean_5 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   return %buf77
triton_red_fused_mean_silu_36 = async_compile.triton('triton_red_fused_mean_silu_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 768000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_36(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1920
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 240)
    x1 = xindex // 240
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_2 + 23520*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rt/crtwqpgei72p7ijehfrlidjzoobi3op6moe2sjrwdrm4rvfgl6v4.py
# Topologically Sorted Source Nodes: [input_51, scale_25], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_51 => add_52, div_16, exp_16, neg_16
#   scale_25 => mean_5
# Graph fragment:
#   %buf77 : Tensor "f32[4, 240, 1, 1, 2][480, 1, 1920, 1920, 240]cuda:0" = PlaceHolder[target=buf77]
#   %buf78 : Tensor "f32[4, 240, 1, 1][240, 1, 960, 960]cuda:0" = PlaceHolder[target=buf78]
#   %neg_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_51,), kwargs = {})
#   %exp_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_52 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_51, %add_52), kwargs = {})
#   %mean_5 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   return %buf78,%mean_5
triton_per_fused_mean_silu_37 = async_compile.triton('triton_per_fused_mean_silu_37', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_37', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 15360, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_37(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 960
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
    r0_2 = r0_index
    x0 = (xindex % 240)
    x1 = xindex // 240
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 240*r0_2 + 480*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m5/cm5n3pdvck4u65ecsmlicolwxdcddc4zrpyo3jnp4uxsyebimrlc.py
# Topologically Sorted Source Nodes: [input_51, scale_25, scale_26, scale_27, scale_28, scale_29, input_52], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_51 => add_52, div_16, exp_16, neg_16
#   input_52 => mul_39
#   scale_25 => mean_5
#   scale_26 => convolution_27
#   scale_27 => add_53, div_17, exp_17, neg_17
#   scale_28 => convolution_28
#   scale_29 => sigmoid_5
# Graph fragment:
#   %buf82 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0" = PlaceHolder[target=buf82]
#   %arg109_1 : Tensor "f32[240][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %add_51 : Tensor "f32[4, 240, 14, 14][47040, 1, 3360, 240]cuda:0" = PlaceHolder[target=add_51]
#   %neg_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_51,), kwargs = {})
#   %exp_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_52 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_51, %add_52), kwargs = {})
#   %mean_5 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_16, [-1, -2], True), kwargs = {})
#   %convolution_27 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_5, %arg106_1, %arg107_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_17 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_27,), kwargs = {})
#   %exp_17 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_17,), kwargs = {})
#   %add_53 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_17, 1), kwargs = {})
#   %div_17 : Tensor "f32[4, 10, 1, 1][10, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_27, %add_53), kwargs = {})
#   %convolution_28 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_17, %arg108_1, %arg109_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_5 : Tensor "f32[4, 240, 1, 1][240, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_28,), kwargs = {})
#   %mul_39 : Tensor "f32[4, 240, 14, 14][47040, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_5, %div_16), kwargs = {})
#   return %mul_39
triton_poi_fused_convolution_mean_mul_sigmoid_silu_38 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2262720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_38(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 188160
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 240)
    x2 = xindex // 47040
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 240*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/k4/ck4yxpa6eq4khgeoqmbtq7xkgfn5pnalu27skxufkvalgjdpj2lx.py
# Topologically Sorted Source Nodes: [input_54], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_54 => add_54, add_55, mul_40, mul_41, rsqrt_17, sub_17, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, unsqueeze_142, unsqueeze_143
# Graph fragment:
#   %convolution_29 : Tensor "f32[4, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=convolution_29]
#   %arg111_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg111_1]
#   %arg112_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %arg113_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg113_1]
#   %arg114_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %unsqueeze_136 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg111_1, -1), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, -1), kwargs = {})
#   %sub_17 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_137), kwargs = {})
#   %add_54 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg112_1, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_17, -1), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_138, -1), kwargs = {})
#   %mul_40 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %unsqueeze_139), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg113_1, -1), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, -1), kwargs = {})
#   %mul_41 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %unsqueeze_141), kwargs = {})
#   %unsqueeze_142 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_143 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_142, -1), kwargs = {})
#   %add_55 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_143), kwargs = {})
#   return %add_55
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 753920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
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


# kernel path: /workspace/work/survey/cache/qt/cqtxk4uvp7mbpzacf3kzyuwvjndf7rak3rcwd6dhd4fbndmewvjl.py
# Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_56 => add_56, add_57, mul_42, mul_43, rsqrt_18, sub_18, unsqueeze_144, unsqueeze_145, unsqueeze_146, unsqueeze_147, unsqueeze_148, unsqueeze_149, unsqueeze_150, unsqueeze_151
#   input_57 => add_58, div_18, exp_18, neg_18
# Graph fragment:
#   %convolution_30 : Tensor "f32[4, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=convolution_30]
#   %arg116_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %arg119_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %add_57 : Tensor "f32[4, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_57]
#   %unsqueeze_144 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg116_1, -1), kwargs = {})
#   %unsqueeze_145 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_144, -1), kwargs = {})
#   %sub_18 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %unsqueeze_145), kwargs = {})
#   %add_56 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg117_1, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
#   %unsqueeze_146 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_18, -1), kwargs = {})
#   %unsqueeze_147 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_146, -1), kwargs = {})
#   %mul_42 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %unsqueeze_147), kwargs = {})
#   %unsqueeze_148 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg118_1, -1), kwargs = {})
#   %unsqueeze_149 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_148, -1), kwargs = {})
#   %mul_43 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %unsqueeze_149), kwargs = {})
#   %unsqueeze_150 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg119_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %add_57 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %unsqueeze_151), kwargs = {})
#   %neg_18 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_57,), kwargs = {})
#   %exp_18 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_58 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_57, %add_58), kwargs = {})
#   return %add_57,%div_18
triton_poi_fused__native_batch_norm_legit_no_training_silu_40 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4523520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_40(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 376320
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


# kernel path: /workspace/work/survey/cache/fn/cfnseh42lv64w5koabaqa4b7ngmww44vbbcmmhybmmu2aarbfwjy.py
# Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_59 => add_59, add_60, mul_44, mul_45, rsqrt_19, sub_19, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
# Graph fragment:
#   %convolution_31 : Tensor "f32[4, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=convolution_31]
#   %arg121_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %arg123_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %arg124_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %unsqueeze_152 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg121_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_31, %unsqueeze_153), kwargs = {})
#   %add_59 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg122_1, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[480][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_59,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_19, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_44 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg123_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_45 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[480, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[480, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_60 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_159), kwargs = {})
#   return %add_60
triton_poi_fused__native_batch_norm_legit_no_training_41 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_41', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4523520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 376320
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


# kernel path: /workspace/work/survey/cache/dv/cdvpe5qfn45l6dezhw4vcapfxyrvhugqpognlzquefcfomoo6brd.py
# Topologically Sorted Source Nodes: [input_60, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_60 => add_61, div_19, exp_19, neg_19
#   scale_30 => mean_6
# Graph fragment:
#   %add_60 : Tensor "f32[4, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_60]
#   %neg_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_60,), kwargs = {})
#   %exp_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_61 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_60, %add_61), kwargs = {})
#   %mean_6 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_19, [-1, -2], True), kwargs = {})
#   return %buf91
triton_red_fused_mean_silu_42 = async_compile.triton('triton_red_fused_mean_silu_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1536000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_42(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3840
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 480)
    x1 = xindex // 480
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_2 + 47040*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xo/cxovok6rd5zfj6up62vmvqhthwwqx4wkxdy6c7desiy37id6ypoh.py
# Topologically Sorted Source Nodes: [input_60, scale_30], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_60 => add_61, div_19, exp_19, neg_19
#   scale_30 => mean_6
# Graph fragment:
#   %buf91 : Tensor "f32[4, 480, 1, 1, 2][960, 1, 3840, 3840, 480]cuda:0" = PlaceHolder[target=buf91]
#   %buf92 : Tensor "f32[4, 480, 1, 1][480, 1, 1920, 1920]cuda:0" = PlaceHolder[target=buf92]
#   %neg_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_60,), kwargs = {})
#   %exp_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_61 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_60, %add_61), kwargs = {})
#   %mean_6 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_19, [-1, -2], True), kwargs = {})
#   return %buf92,%mean_6
triton_per_fused_mean_silu_43 = async_compile.triton('triton_per_fused_mean_silu_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 30720, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_43(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1920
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
    r0_2 = r0_index
    x0 = (xindex % 480)
    x1 = xindex // 480
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 480*r0_2 + 960*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zp/czprxtxqzckj3j674xtv7ez3h5frhvk35avrsccw7lbiguocuwpq.py
# Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_60 => add_61, div_19, exp_19, neg_19
#   scale_30 => mean_6
#   scale_31 => convolution_32
#   scale_32 => add_62, div_20, exp_20, neg_20
# Graph fragment:
#   %buf94 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0" = PlaceHolder[target=buf94]
#   %arg126_1 : Tensor "f32[20][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %neg_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_60,), kwargs = {})
#   %exp_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_61 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_60, %add_61), kwargs = {})
#   %mean_6 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_19, [-1, -2], True), kwargs = {})
#   %convolution_32 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_6, %arg125_1, %arg126_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_32,), kwargs = {})
#   %exp_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_20,), kwargs = {})
#   %add_62 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_20, 1), kwargs = {})
#   %div_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_32, %add_62), kwargs = {})
#   return %div_20
triton_poi_fused_convolution_mean_silu_44 = async_compile.triton('triton_poi_fused_convolution_mean_silu_44', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_44(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 80
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 20)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l2/cl2sfwwg6v7pbjkxzhtlr2zrfr3nx37fji2ysjkzumavukz642li.py
# Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32, scale_33, scale_34, input_61], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_60 => add_61, div_19, exp_19, neg_19
#   input_61 => mul_46
#   scale_30 => mean_6
#   scale_31 => convolution_32
#   scale_32 => add_62, div_20, exp_20, neg_20
#   scale_33 => convolution_33
#   scale_34 => sigmoid_6
# Graph fragment:
#   %buf96 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0" = PlaceHolder[target=buf96]
#   %arg128_1 : Tensor "f32[480][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %add_60 : Tensor "f32[4, 480, 14, 14][94080, 1, 6720, 480]cuda:0" = PlaceHolder[target=add_60]
#   %neg_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_60,), kwargs = {})
#   %exp_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_61 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_60, %add_61), kwargs = {})
#   %mean_6 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_19, [-1, -2], True), kwargs = {})
#   %convolution_32 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_6, %arg125_1, %arg126_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_32,), kwargs = {})
#   %exp_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_20,), kwargs = {})
#   %add_62 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_20, 1), kwargs = {})
#   %div_20 : Tensor "f32[4, 20, 1, 1][20, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_32, %add_62), kwargs = {})
#   %convolution_33 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_20, %arg127_1, %arg128_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_6 : Tensor "f32[4, 480, 1, 1][480, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_33,), kwargs = {})
#   %mul_46 : Tensor "f32[4, 480, 14, 14][94080, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_6, %div_19), kwargs = {})
#   return %mul_46
triton_poi_fused_convolution_mean_mul_sigmoid_silu_45 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4525440}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_45(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 376320
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 480)
    x2 = xindex // 94080
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 480*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cm/ccme46snvkf6dbo6cbmml7fwkozxzsgn4fr4quvxd3hhyqzez2p7.py
# Topologically Sorted Source Nodes: [input_63, result_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_63 => add_63, add_64, mul_47, mul_48, rsqrt_20, sub_20, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   result_2 => add_65
# Graph fragment:
#   %convolution_34 : Tensor "f32[4, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=convolution_34]
#   %arg130_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg130_1]
#   %arg131_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %arg132_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg132_1]
#   %arg133_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg133_1]
#   %add_55 : Tensor "f32[4, 80, 14, 14][15680, 1, 1120, 80]cuda:0" = PlaceHolder[target=add_55]
#   %unsqueeze_160 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %sub_20 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_161), kwargs = {})
#   %add_63 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg131_1, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_63,), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_20, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_47 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg132_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %mul_48 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_47, %unsqueeze_165), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg133_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %add_64 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_48, %unsqueeze_167), kwargs = {})
#   %add_65 : Tensor "f32[4, 80, 14, 14][15680, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_64, %add_55), kwargs = {})
#   return %add_65
triton_poi_fused__native_batch_norm_legit_no_training_add_46 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_46', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1004800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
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


# kernel path: /workspace/work/survey/cache/ar/carnolu2uit7mwh7kzze2jv2wipnqxt2mt2tha24u3bar5dw7t6x.py
# Topologically Sorted Source Nodes: [input_81], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_81 => add_83, add_84, mul_61, mul_62, rsqrt_26, sub_26, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215
# Graph fragment:
#   %convolution_44 : Tensor "f32[4, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=convolution_44]
#   %arg168_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg168_1]
#   %arg169_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %arg170_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg170_1]
#   %arg171_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg171_1]
#   %unsqueeze_208 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg168_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %sub_26 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_44, %unsqueeze_209), kwargs = {})
#   %add_83 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg169_1, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_83,), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_26, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %mul_61 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %unsqueeze_211), kwargs = {})
#   %unsqueeze_212 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg170_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %mul_62 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_61, %unsqueeze_213), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg171_1, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %add_84 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_62, %unsqueeze_215), kwargs = {})
#   return %add_84
triton_poi_fused__native_batch_norm_legit_no_training_47 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_47', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_47', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1055488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_47(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 87808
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


# kernel path: /workspace/work/survey/cache/6n/c6nzecc76ozshuibldhuoijgg2hcqjl3rfvr6ziiywnqzxw3pl4i.py
# Topologically Sorted Source Nodes: [input_83, input_84], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_83 => add_85, add_86, mul_63, mul_64, rsqrt_27, sub_27, unsqueeze_216, unsqueeze_217, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223
#   input_84 => add_87, div_27, exp_27, neg_27
# Graph fragment:
#   %convolution_45 : Tensor "f32[4, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=convolution_45]
#   %arg173_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg173_1]
#   %arg174_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg174_1]
#   %arg175_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %arg176_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg176_1]
#   %add_86 : Tensor "f32[4, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_86]
#   %unsqueeze_216 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg173_1, -1), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_216, -1), kwargs = {})
#   %sub_27 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_45, %unsqueeze_217), kwargs = {})
#   %add_85 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg174_1, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_85,), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_27, -1), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_218, -1), kwargs = {})
#   %mul_63 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %unsqueeze_219), kwargs = {})
#   %unsqueeze_220 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg175_1, -1), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_220, -1), kwargs = {})
#   %mul_64 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_63, %unsqueeze_221), kwargs = {})
#   %unsqueeze_222 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg176_1, -1), kwargs = {})
#   %unsqueeze_223 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_222, -1), kwargs = {})
#   %add_86 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %unsqueeze_223), kwargs = {})
#   %neg_27 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_86,), kwargs = {})
#   %exp_27 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_87 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_86, %add_87), kwargs = {})
#   return %add_86,%div_27
triton_poi_fused__native_batch_norm_legit_no_training_silu_48 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_48', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6332928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_48(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 526848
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


# kernel path: /workspace/work/survey/cache/o3/co3fwn2msfog7huw6hazv67uns3iy64j236tdrullsqofzli3ibm.py
# Topologically Sorted Source Nodes: [input_86], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_86 => add_88, add_89, mul_65, mul_66, rsqrt_28, sub_28, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
# Graph fragment:
#   %convolution_46 : Tensor "f32[4, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=convolution_46]
#   %arg178_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %arg179_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg179_1]
#   %arg180_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %arg181_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg181_1]
#   %unsqueeze_224 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg178_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %sub_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_46, %unsqueeze_225), kwargs = {})
#   %add_88 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg179_1, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_88,), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_28, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %mul_65 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %unsqueeze_227), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg180_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_66 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_65, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg181_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_89 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_66, %unsqueeze_231), kwargs = {})
#   return %add_89
triton_poi_fused__native_batch_norm_legit_no_training_49 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_49', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_49', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6332928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_49(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 526848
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


# kernel path: /workspace/work/survey/cache/sj/csje3oep2kxoohwmvffg3ur6hzwiyqibzjw5vhasuo2jdftb3qu6.py
# Topologically Sorted Source Nodes: [input_87, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_87 => add_90, div_28, exp_28, neg_28
#   scale_45 => mean_9
# Graph fragment:
#   %add_89 : Tensor "f32[4, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_89]
#   %neg_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_89,), kwargs = {})
#   %exp_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_90 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_89, %add_90), kwargs = {})
#   %mean_9 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_28, [-1, -2], True), kwargs = {})
#   return %buf133
triton_red_fused_mean_silu_50 = async_compile.triton('triton_red_fused_mean_silu_50', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_mean_silu_50', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2150400, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_mean_silu_50(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 5376
    r0_numel = 98
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 672)
    x1 = xindex // 672
    _tmp7 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 65856*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = -tmp0
        tmp2 = libdevice.exp(tmp1)
        tmp3 = tl.full([1, 1], 1.0, tl.float32)
        tmp4 = tmp2 + tmp3
        tmp5 = (tmp0 / tmp4)
        tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
        tmp8 = _tmp7 + tmp6
        _tmp7 = tl.where(r0_mask & xmask, tmp8, _tmp7)
    tmp7 = tl.sum(_tmp7, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2b/c2bmnvgwq6mealgtpbo35gp5gusd2aykgorbh5tdw6f4orvsv7pg.py
# Topologically Sorted Source Nodes: [input_87, scale_45], Original ATen: [aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_87 => add_90, div_28, exp_28, neg_28
#   scale_45 => mean_9
# Graph fragment:
#   %buf133 : Tensor "f32[4, 672, 1, 1, 2][1344, 1, 5376, 5376, 672]cuda:0" = PlaceHolder[target=buf133]
#   %buf134 : Tensor "f32[4, 672, 1, 1][672, 1, 2688, 2688]cuda:0" = PlaceHolder[target=buf134]
#   %neg_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_89,), kwargs = {})
#   %exp_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_90 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_89, %add_90), kwargs = {})
#   %mean_9 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_28, [-1, -2], True), kwargs = {})
#   return %buf134,%mean_9
triton_per_fused_mean_silu_51 = async_compile.triton('triton_per_fused_mean_silu_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_silu_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 43008, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_silu_51(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2688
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
    r0_2 = r0_index
    x0 = (xindex % 672)
    x1 = xindex // 672
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*r0_2 + 1344*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tmp5 = tl.full([1, 1], 196.0, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tl.store(in_out_ptr0 + (x3), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bb/cbbql5iol6gjc4aggsf4f7fa36u7inyra7swtaf6a7rnyqg2gzhx.py
# Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_87 => add_90, div_28, exp_28, neg_28
#   scale_45 => mean_9
#   scale_46 => convolution_47
#   scale_47 => add_91, div_29, exp_29, neg_29
# Graph fragment:
#   %buf136 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0" = PlaceHolder[target=buf136]
#   %arg183_1 : Tensor "f32[28][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %neg_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_89,), kwargs = {})
#   %exp_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_90 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_89, %add_90), kwargs = {})
#   %mean_9 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_28, [-1, -2], True), kwargs = {})
#   %convolution_47 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_9, %arg182_1, %arg183_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_47,), kwargs = {})
#   %exp_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_29,), kwargs = {})
#   %add_91 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_29, 1), kwargs = {})
#   %div_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_47, %add_91), kwargs = {})
#   return %div_29
triton_poi_fused_convolution_mean_silu_52 = async_compile.triton('triton_poi_fused_convolution_mean_silu_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_52(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 28)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gp/cgpugoqjtewgwklfj2cljgdsbcewoi2kzc4w2ma3oercoctzn5na.py
# Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47, scale_48, scale_49, input_88], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_87 => add_90, div_28, exp_28, neg_28
#   input_88 => mul_67
#   scale_45 => mean_9
#   scale_46 => convolution_47
#   scale_47 => add_91, div_29, exp_29, neg_29
#   scale_48 => convolution_48
#   scale_49 => sigmoid_9
# Graph fragment:
#   %buf138 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=buf138]
#   %arg185_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %add_89 : Tensor "f32[4, 672, 14, 14][131712, 1, 9408, 672]cuda:0" = PlaceHolder[target=add_89]
#   %neg_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_89,), kwargs = {})
#   %exp_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_90 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_89, %add_90), kwargs = {})
#   %mean_9 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_28, [-1, -2], True), kwargs = {})
#   %convolution_47 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_9, %arg182_1, %arg183_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_47,), kwargs = {})
#   %exp_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_29,), kwargs = {})
#   %add_91 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_29, 1), kwargs = {})
#   %div_29 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_47, %add_91), kwargs = {})
#   %convolution_48 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_29, %arg184_1, %arg185_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_9 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_48,), kwargs = {})
#   %mul_67 : Tensor "f32[4, 672, 14, 14][131712, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_9, %div_28), kwargs = {})
#   return %mul_67
triton_poi_fused_convolution_mean_mul_sigmoid_silu_53 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_53', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6335616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_53(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 526848
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex // 131712
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ha/chaweljcooeq5idd6efibr2w43jz3j6ccush3nef3qln74ikibpq.py
# Topologically Sorted Source Nodes: [input_90, result_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_90 => add_92, add_93, mul_68, mul_69, rsqrt_29, sub_29, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, unsqueeze_236, unsqueeze_237, unsqueeze_238, unsqueeze_239
#   result_4 => add_94
# Graph fragment:
#   %convolution_49 : Tensor "f32[4, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=convolution_49]
#   %arg187_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg187_1]
#   %arg188_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg188_1]
#   %arg189_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg189_1]
#   %arg190_1 : Tensor "f32[112][1]cuda:0" = PlaceHolder[target=arg190_1]
#   %add_84 : Tensor "f32[4, 112, 14, 14][21952, 1, 1568, 112]cuda:0" = PlaceHolder[target=add_84]
#   %unsqueeze_232 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_232, -1), kwargs = {})
#   %sub_29 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_49, %unsqueeze_233), kwargs = {})
#   %add_92 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg188_1, 1e-05), kwargs = {})
#   %rsqrt_29 : Tensor "f32[112][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_92,), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_29, -1), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, -1), kwargs = {})
#   %mul_68 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %unsqueeze_235), kwargs = {})
#   %unsqueeze_236 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg189_1, -1), kwargs = {})
#   %unsqueeze_237 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_236, -1), kwargs = {})
#   %mul_69 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %unsqueeze_237), kwargs = {})
#   %unsqueeze_238 : Tensor "f32[112, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg190_1, -1), kwargs = {})
#   %unsqueeze_239 : Tensor "f32[112, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_238, -1), kwargs = {})
#   %add_93 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %unsqueeze_239), kwargs = {})
#   %add_94 : Tensor "f32[4, 112, 14, 14][21952, 196, 14, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_93, %add_84), kwargs = {})
#   return %add_94
triton_poi_fused__native_batch_norm_legit_no_training_add_54 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_54', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_54', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1406720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_54(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 87808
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


# kernel path: /workspace/work/survey/cache/d6/cd6wspkhghb3ubg55avdbnmyivd53x2peiytohmez6zufc3xsykn.py
# Topologically Sorted Source Nodes: [input_104, input_105, scale_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_104 => add_108, add_109, mul_79, mul_80, rsqrt_34, sub_34, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279
#   input_105 => add_110, div_34, exp_34, neg_34
#   scale_55 => mean_11
# Graph fragment:
#   %convolution_56 : Tensor "f32[4, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=convolution_56]
#   %arg216_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg216_1]
#   %arg217_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %add_109 : Tensor "f32[4, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=add_109]
#   %buf161 : Tensor "f32[4, 672, 1, 1][672, 1, 2688, 2688]cuda:0" = PlaceHolder[target=buf161]
#   %unsqueeze_272 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg216_1, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %sub_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_56, %unsqueeze_273), kwargs = {})
#   %add_108 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg217_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[672][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_108,), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %mul_79 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_34, %unsqueeze_275), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, -1), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, -1), kwargs = {})
#   %mul_80 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %unsqueeze_277), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[672, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, -1), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[672, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_278, -1), kwargs = {})
#   %add_109 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_80, %unsqueeze_279), kwargs = {})
#   %neg_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_109,), kwargs = {})
#   %exp_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_34,), kwargs = {})
#   %add_110 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_34, 1), kwargs = {})
#   %div_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_109, %add_110), kwargs = {})
#   %mean_11 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_34, [-1, -2], True), kwargs = {})
#   return %add_109,%buf161,%mean_11
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_55 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_55', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_55', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1612800, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_55(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2688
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
    x0 = (xindex % 672)
    x1 = xindex // 672
    x3 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0 + 672*r0_2 + 32928*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 49.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr0 + (x0 + 672*r0_2 + 32928*x1), tmp11, r0_mask & xmask)
    tl.store(in_out_ptr1 + (x3), tmp22, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4e/c4ejp3p2n44yl5vaydj25t3xkncugoyeiiytwdeiyn3toyyd3awm.py
# Topologically Sorted Source Nodes: [input_105, scale_55, scale_56, scale_57, scale_58, scale_59, input_106], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_105 => add_110, div_34, exp_34, neg_34
#   input_106 => mul_81
#   scale_55 => mean_11
#   scale_56 => convolution_57
#   scale_57 => add_111, div_35, exp_35, neg_35
#   scale_58 => convolution_58
#   scale_59 => sigmoid_11
# Graph fragment:
#   %buf165 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0" = PlaceHolder[target=buf165]
#   %arg223_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %add_109 : Tensor "f32[4, 672, 7, 7][32928, 1, 4704, 672]cuda:0" = PlaceHolder[target=add_109]
#   %neg_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_109,), kwargs = {})
#   %exp_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_34,), kwargs = {})
#   %add_110 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_34, 1), kwargs = {})
#   %div_34 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_109, %add_110), kwargs = {})
#   %mean_11 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_34, [-1, -2], True), kwargs = {})
#   %convolution_57 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_11, %arg220_1, %arg221_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_35 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_57,), kwargs = {})
#   %exp_35 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_35,), kwargs = {})
#   %add_111 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_35, 1), kwargs = {})
#   %div_35 : Tensor "f32[4, 28, 1, 1][28, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_57, %add_111), kwargs = {})
#   %convolution_58 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_35, %arg222_1, %arg223_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_11 : Tensor "f32[4, 672, 1, 1][672, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_58,), kwargs = {})
#   %mul_81 : Tensor "f32[4, 672, 7, 7][32928, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_11, %div_34), kwargs = {})
#   return %mul_81
triton_poi_fused_convolution_mean_mul_sigmoid_silu_56 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_56', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_56', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1593984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_56(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131712
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
    x2 = xindex // 32928
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 672*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vl/cvl54rhw5buxxv24uclrq36qz7liq2obyo5kiubdnaazs3ztr62y.py
# Topologically Sorted Source Nodes: [input_108], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_108 => add_112, add_113, mul_82, mul_83, rsqrt_35, sub_35, unsqueeze_280, unsqueeze_281, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287
# Graph fragment:
#   %convolution_59 : Tensor "f32[4, 192, 7, 7][9408, 1, 1344, 192]cuda:0" = PlaceHolder[target=convolution_59]
#   %arg225_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %arg226_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg226_1]
#   %arg227_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg227_1]
#   %arg228_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg228_1]
#   %unsqueeze_280 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, -1), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, -1), kwargs = {})
#   %sub_35 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_59, %unsqueeze_281), kwargs = {})
#   %add_112 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg226_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_112,), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, -1), kwargs = {})
#   %mul_82 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %unsqueeze_283), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg227_1, -1), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_284, -1), kwargs = {})
#   %mul_83 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_285), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg228_1, -1), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, -1), kwargs = {})
#   %add_113 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_287), kwargs = {})
#   return %add_113
triton_poi_fused__native_batch_norm_legit_no_training_57 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_57', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_57', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 454656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_57(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 192)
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


# kernel path: /workspace/work/survey/cache/cj/ccj3szn5ibevev25rlc3eimxvwvoosikogucemffqpyrpmwzicyd.py
# Topologically Sorted Source Nodes: [input_110, input_111], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   input_110 => add_114, add_115, mul_84, mul_85, rsqrt_36, sub_36, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, unsqueeze_294, unsqueeze_295
#   input_111 => add_116, div_36, exp_36, neg_36
# Graph fragment:
#   %convolution_60 : Tensor "f32[4, 1152, 7, 7][56448, 1, 8064, 1152]cuda:0" = PlaceHolder[target=convolution_60]
#   %arg230_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg230_1]
#   %arg231_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %arg232_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %arg233_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg233_1]
#   %add_115 : Tensor "f32[4, 1152, 7, 7][56448, 1, 8064, 1152]cuda:0" = PlaceHolder[target=add_115]
#   %unsqueeze_288 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg230_1, -1), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, -1), kwargs = {})
#   %sub_36 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_60, %unsqueeze_289), kwargs = {})
#   %add_114 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg231_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_114,), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_290, -1), kwargs = {})
#   %mul_84 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %unsqueeze_291), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg232_1, -1), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, -1), kwargs = {})
#   %mul_85 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %unsqueeze_293), kwargs = {})
#   %unsqueeze_294 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg233_1, -1), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_294, -1), kwargs = {})
#   %add_115 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %unsqueeze_295), kwargs = {})
#   %neg_36 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_115,), kwargs = {})
#   %exp_36 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_36,), kwargs = {})
#   %add_116 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_36, 1), kwargs = {})
#   %div_36 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_115, %add_116), kwargs = {})
#   return %add_115,%div_36
triton_poi_fused__native_batch_norm_legit_no_training_silu_58 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_58', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_58', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2727936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_58(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 225792
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 1152)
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


# kernel path: /workspace/work/survey/cache/ow/cowr7nox663hoajitgkirbjkhajehpfcumhmm2lmydkkwawrahdr.py
# Topologically Sorted Source Nodes: [input_113, input_114, scale_60], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_113 => add_117, add_118, mul_86, mul_87, rsqrt_37, sub_37, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303
#   input_114 => add_119, div_37, exp_37, neg_37
#   scale_60 => mean_12
# Graph fragment:
#   %convolution_61 : Tensor "f32[4, 1152, 7, 7][56448, 1, 8064, 1152]cuda:0" = PlaceHolder[target=convolution_61]
#   %arg235_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg235_1]
#   %arg236_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %arg237_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %arg238_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %add_118 : Tensor "f32[4, 1152, 7, 7][56448, 1, 8064, 1152]cuda:0" = PlaceHolder[target=add_118]
#   %buf174 : Tensor "f32[4, 1152, 1, 1][1152, 1, 4608, 4608]cuda:0" = PlaceHolder[target=buf174]
#   %unsqueeze_296 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg235_1, -1), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_296, -1), kwargs = {})
#   %sub_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_61, %unsqueeze_297), kwargs = {})
#   %add_117 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg236_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[1152][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_117,), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, -1), kwargs = {})
#   %mul_86 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %unsqueeze_299), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg237_1, -1), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, -1), kwargs = {})
#   %mul_87 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %unsqueeze_301), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[1152, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg238_1, -1), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[1152, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_302, -1), kwargs = {})
#   %add_118 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_303), kwargs = {})
#   %neg_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_118,), kwargs = {})
#   %exp_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_37,), kwargs = {})
#   %add_119 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_37, 1), kwargs = {})
#   %div_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_118, %add_119), kwargs = {})
#   %mean_12 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_37, [-1, -2], True), kwargs = {})
#   return %add_118,%buf174,%mean_12
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2764800, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4608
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
    x0 = (xindex % 1152)
    x1 = xindex // 1152
    x3 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0 + 1152*r0_2 + 56448*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 49.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr0 + (x0 + 1152*r0_2 + 56448*x1), tmp11, r0_mask & xmask)
    tl.store(in_out_ptr1 + (x3), tmp22, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jz/cjzwjunrxnsg52mnwrlnyf73ymsq3ymrvmckfamqnng2lmisgel2.py
# Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62], Original ATen: [aten.silu, aten.mean, aten.convolution]
# Source node to ATen node mapping:
#   input_114 => add_119, div_37, exp_37, neg_37
#   scale_60 => mean_12
#   scale_61 => convolution_62
#   scale_62 => add_120, div_38, exp_38, neg_38
# Graph fragment:
#   %buf176 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0" = PlaceHolder[target=buf176]
#   %arg240_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %neg_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_118,), kwargs = {})
#   %exp_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_37,), kwargs = {})
#   %add_119 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_37, 1), kwargs = {})
#   %div_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_118, %add_119), kwargs = {})
#   %mean_12 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_37, [-1, -2], True), kwargs = {})
#   %convolution_62 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_12, %arg239_1, %arg240_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_62,), kwargs = {})
#   %exp_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_38,), kwargs = {})
#   %add_120 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_38, 1), kwargs = {})
#   %div_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_62, %add_120), kwargs = {})
#   return %div_38
triton_poi_fused_convolution_mean_silu_60 = async_compile.triton('triton_poi_fused_convolution_mean_silu_60', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_silu_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2496}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_silu_60(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/if/cifnmm3tlm3v264arhqvhrvc76z4b3dfs26rwf4lfsmiboaetzjs.py
# Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62, scale_63, scale_64, input_115], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
# Source node to ATen node mapping:
#   input_114 => add_119, div_37, exp_37, neg_37
#   input_115 => mul_88
#   scale_60 => mean_12
#   scale_61 => convolution_62
#   scale_62 => add_120, div_38, exp_38, neg_38
#   scale_63 => convolution_63
#   scale_64 => sigmoid_12
# Graph fragment:
#   %buf178 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0" = PlaceHolder[target=buf178]
#   %arg242_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %add_118 : Tensor "f32[4, 1152, 7, 7][56448, 1, 8064, 1152]cuda:0" = PlaceHolder[target=add_118]
#   %neg_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_118,), kwargs = {})
#   %exp_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_37,), kwargs = {})
#   %add_119 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_37, 1), kwargs = {})
#   %div_37 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_118, %add_119), kwargs = {})
#   %mean_12 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_37, [-1, -2], True), kwargs = {})
#   %convolution_62 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%mean_12, %arg239_1, %arg240_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_62,), kwargs = {})
#   %exp_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_38,), kwargs = {})
#   %add_120 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_38, 1), kwargs = {})
#   %div_38 : Tensor "f32[4, 48, 1, 1][48, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_62, %add_120), kwargs = {})
#   %convolution_63 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_38, %arg241_1, %arg242_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %sigmoid_12 : Tensor "f32[4, 1152, 1, 1][1152, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sigmoid.default](args = (%convolution_63,), kwargs = {})
#   %mul_88 : Tensor "f32[4, 1152, 7, 7][56448, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sigmoid_12, %div_37), kwargs = {})
#   return %mul_88
triton_poi_fused_convolution_mean_mul_sigmoid_silu_61 = async_compile.triton('triton_poi_fused_convolution_mean_mul_sigmoid_silu_61', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_convolution_mean_mul_sigmoid_silu_61', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2732544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_mean_mul_sigmoid_silu_61(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 225792
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1152)
    x2 = xindex // 56448
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 1152*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.sigmoid(tmp2)
    tmp5 = -tmp4
    tmp6 = libdevice.exp(tmp5)
    tmp7 = tl.full([1], 1.0, tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = (tmp4 / tmp8)
    tmp10 = tmp3 * tmp9
    tl.store(in_out_ptr0 + (x3), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ya/cyatzncody6p3eauds6jro7md2m6twatccrlidba4ogibkzgktly.py
# Topologically Sorted Source Nodes: [input_117, result_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   input_117 => add_121, add_122, mul_89, mul_90, rsqrt_38, sub_38, unsqueeze_304, unsqueeze_305, unsqueeze_306, unsqueeze_307, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311
#   result_6 => add_123
# Graph fragment:
#   %convolution_64 : Tensor "f32[4, 192, 7, 7][9408, 1, 1344, 192]cuda:0" = PlaceHolder[target=convolution_64]
#   %arg244_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg244_1]
#   %arg245_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg245_1]
#   %arg246_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg246_1]
#   %arg247_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg247_1]
#   %add_113 : Tensor "f32[4, 192, 7, 7][9408, 1, 1344, 192]cuda:0" = PlaceHolder[target=add_113]
#   %unsqueeze_304 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg244_1, -1), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, -1), kwargs = {})
#   %sub_38 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_64, %unsqueeze_305), kwargs = {})
#   %add_121 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg245_1, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %unsqueeze_306 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_38, -1), kwargs = {})
#   %unsqueeze_307 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_306, -1), kwargs = {})
#   %mul_89 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %unsqueeze_307), kwargs = {})
#   %unsqueeze_308 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg246_1, -1), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_308, -1), kwargs = {})
#   %mul_90 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_89, %unsqueeze_309), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg247_1, -1), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, -1), kwargs = {})
#   %add_122 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_90, %unsqueeze_311), kwargs = {})
#   %add_123 : Tensor "f32[4, 192, 7, 7][9408, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_122, %add_113), kwargs = {})
#   return %add_123
triton_poi_fused__native_batch_norm_legit_no_training_add_62 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_62', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_62', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 605184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_62(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 192)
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


# kernel path: /workspace/work/survey/cache/wi/cwinjpnd5b7mz5cqnav764d4pklidxfyxn5erqdxixgfgz6bwsrh.py
# Topologically Sorted Source Nodes: [input_144], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   input_144 => add_151, add_152, mul_110, mul_111, rsqrt_47, sub_47, unsqueeze_376, unsqueeze_377, unsqueeze_378, unsqueeze_379, unsqueeze_380, unsqueeze_381, unsqueeze_382, unsqueeze_383
# Graph fragment:
#   %convolution_79 : Tensor "f32[4, 320, 7, 7][15680, 1, 2240, 320]cuda:0" = PlaceHolder[target=convolution_79]
#   %arg301_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg301_1]
#   %arg302_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg302_1]
#   %arg303_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg303_1]
#   %arg304_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg304_1]
#   %unsqueeze_376 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg301_1, -1), kwargs = {})
#   %unsqueeze_377 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_376, -1), kwargs = {})
#   %sub_47 : Tensor "f32[4, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_79, %unsqueeze_377), kwargs = {})
#   %add_151 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg302_1, 1e-05), kwargs = {})
#   %rsqrt_47 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_151,), kwargs = {})
#   %unsqueeze_378 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_47, -1), kwargs = {})
#   %unsqueeze_379 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_378, -1), kwargs = {})
#   %mul_110 : Tensor "f32[4, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %unsqueeze_379), kwargs = {})
#   %unsqueeze_380 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg303_1, -1), kwargs = {})
#   %unsqueeze_381 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_380, -1), kwargs = {})
#   %mul_111 : Tensor "f32[4, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_110, %unsqueeze_381), kwargs = {})
#   %unsqueeze_382 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg304_1, -1), kwargs = {})
#   %unsqueeze_383 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_382, -1), kwargs = {})
#   %add_152 : Tensor "f32[4, 320, 7, 7][15680, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_111, %unsqueeze_383), kwargs = {})
#   return %add_152
triton_poi_fused__native_batch_norm_legit_no_training_63 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_63', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_63', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 757760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_63(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 62720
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
    tl.store(in_out_ptr0 + (x2), tmp11, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gg/cggfvlclzznzqretagmzfioewsqp36czgqomhvw6tmcfxuzurmtn.py
# Topologically Sorted Source Nodes: [input_146, input_147, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   input_146 => add_153, add_154, mul_112, mul_113, rsqrt_48, sub_48, unsqueeze_384, unsqueeze_385, unsqueeze_386, unsqueeze_387, unsqueeze_388, unsqueeze_389, unsqueeze_390, unsqueeze_391
#   input_147 => add_155, div_48, exp_48, neg_48
#   x => mean_16
# Graph fragment:
#   %convolution_80 : Tensor "f32[4, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0" = PlaceHolder[target=convolution_80]
#   %arg306_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg306_1]
#   %arg307_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg307_1]
#   %arg308_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg308_1]
#   %arg309_1 : Tensor "f32[1280][1]cuda:0" = PlaceHolder[target=arg309_1]
#   %add_154 : Tensor "f32[4, 1280, 7, 7][62720, 1, 8960, 1280]cuda:0" = PlaceHolder[target=add_154]
#   %buf223 : Tensor "f32[4, 1280, 1, 1][1280, 1, 5120, 5120]cuda:0" = PlaceHolder[target=buf223]
#   %unsqueeze_384 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg306_1, -1), kwargs = {})
#   %unsqueeze_385 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_384, -1), kwargs = {})
#   %sub_48 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_80, %unsqueeze_385), kwargs = {})
#   %add_153 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg307_1, 1e-05), kwargs = {})
#   %rsqrt_48 : Tensor "f32[1280][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_153,), kwargs = {})
#   %unsqueeze_386 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_48, -1), kwargs = {})
#   %unsqueeze_387 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_386, -1), kwargs = {})
#   %mul_112 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_48, %unsqueeze_387), kwargs = {})
#   %unsqueeze_388 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg308_1, -1), kwargs = {})
#   %unsqueeze_389 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_388, -1), kwargs = {})
#   %mul_113 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_112, %unsqueeze_389), kwargs = {})
#   %unsqueeze_390 : Tensor "f32[1280, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg309_1, -1), kwargs = {})
#   %unsqueeze_391 : Tensor "f32[1280, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_390, -1), kwargs = {})
#   %add_154 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_113, %unsqueeze_391), kwargs = {})
#   %neg_48 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_154,), kwargs = {})
#   %exp_48 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_48,), kwargs = {})
#   %add_155 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_48, 1), kwargs = {})
#   %div_48 : Tensor "f32[4, 1280, 7, 7][62720, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_154, %add_155), kwargs = {})
#   %mean_16 : Tensor "f32[4, 1280, 1, 1][1280, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_48, [-1, -2], True), kwargs = {})
#   return %add_154,%buf223,%mean_16
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_64 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_64', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_64', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1064960, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_64(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 5120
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
    x0 = (xindex % 1280)
    x1 = xindex // 1280
    x3 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0 + 1280*r0_2 + 62720*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tl.full([1, 1], 49.0, tl.float32)
    tmp22 = (tmp20 / tmp21)
    tl.store(in_out_ptr1 + (x3), tmp22, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1 = args
        args.clear()
        assert_size_stride(arg1_1, (4, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((4, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg1_1, buf0, 12, 50176, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg0_1, (32, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((32, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 96, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (4, 32, 112, 112), (401408, 1, 3584, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            buf4 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [input_2, input_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_2.run(buf4, arg2_1, arg3_1, arg4_1, arg5_1, 1605632, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (32, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_3, input_4], Original ATen: [aten.silu, aten.convolution]
            buf5 = extern_kernels.convolution(buf4, arg6_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=32, bias=None)
            assert_tensor_metadata(buf5, (4, 32, 112, 112), (401408, 1, 3584, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            del buf4
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = buf5; del buf5  # reuse
            # Topologically Sorted Source Nodes: [input_5], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_3.run(buf6, arg7_1, arg8_1, arg9_1, arg10_1, 1605632, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            buf7 = empty_strided_cuda((4, 32, 1, 1, 98), (3136, 1, 12544, 12544, 32), torch.float32)
            # Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_4.run(buf6, buf7, 12544, 128, stream=raw_stream0)
            buf8 = empty_strided_cuda((4, 32, 1, 1), (32, 1, 128, 128), torch.float32)
            buf9 = reinterpret_tensor(buf8, (4, 32, 1, 1), (32, 1, 1, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_5.run(buf9, buf7, 128, 98, stream=raw_stream0)
            del buf7
            assert_size_stride(arg11_1, (8, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf10 = extern_kernels.convolution(buf9, arg11_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf10, (4, 8, 1, 1), (8, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf9
            assert_size_stride(arg12_1, (8, ), (1, ), 'input')
            buf11 = buf10; del buf10  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_6.run(buf11, arg12_1, 32, stream=raw_stream0)
            del arg12_1
            assert_size_stride(arg13_1, (32, 8, 1, 1), (8, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf12 = extern_kernels.convolution(buf11, arg13_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (4, 32, 1, 1), (32, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg13_1
            del buf11
            assert_size_stride(arg14_1, (32, ), (1, ), 'input')
            buf13 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3, scale_4, input_7], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_7.run(buf13, buf12, arg14_1, 1605632, stream=raw_stream0)
            del arg14_1
            del buf12
            assert_size_stride(arg15_1, (16, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_6, scale, scale_1, scale_2, scale_3, scale_4, input_7, input_8], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf14 = extern_kernels.convolution(buf13, arg15_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf14, (4, 16, 112, 112), (200704, 1, 1792, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg15_1
            del buf13
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1, arg19_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_8.run(buf15, arg16_1, arg17_1, arg18_1, arg19_1, 802816, stream=raw_stream0)
            del arg16_1
            del arg17_1
            del arg18_1
            del arg19_1
            assert_size_stride(arg20_1, (96, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_9, input_10], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg20_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf16, (4, 96, 112, 112), (1204224, 1, 10752, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg20_1
            del buf15
            assert_size_stride_grouped((arg21_1, arg22_1, arg23_1, arg24_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [input_11, input_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_9.run(buf18, arg21_1, arg22_1, arg23_1, arg24_1, 4816896, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            assert_size_stride(arg25_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_12, input_13], Original ATen: [aten.silu, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg25_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf19, (4, 96, 56, 56), (301056, 1, 5376, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg25_1
            del buf18
            assert_size_stride_grouped((arg26_1, arg27_1, arg28_1, arg29_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [input_14], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf20, arg26_1, arg27_1, arg28_1, arg29_1, 1204224, stream=raw_stream0)
            del arg26_1
            del arg27_1
            del arg28_1
            del arg29_1
            buf21 = empty_strided_cuda((4, 96, 1, 1, 25), (2400, 1, 9600, 9600, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_15, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_11.run(buf20, buf21, 9600, 126, stream=raw_stream0)
            buf22 = empty_strided_cuda((4, 96, 1, 1), (96, 1, 384, 384), torch.float32)
            buf23 = reinterpret_tensor(buf22, (4, 96, 1, 1), (96, 1, 1, 1), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [input_15, scale_5], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_12.run(buf23, buf21, 384, 25, stream=raw_stream0)
            del buf21
            assert_size_stride(arg30_1, (4, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, scale_5, scale_6], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf24 = extern_kernels.convolution(buf23, arg30_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf24, (4, 4, 1, 1), (4, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg30_1
            del buf23
            assert_size_stride(arg31_1, (4, ), (1, ), 'input')
            buf25 = buf24; del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_13.run(buf25, arg31_1, 16, stream=raw_stream0)
            del arg31_1
            assert_size_stride(arg32_1, (96, 4, 1, 1), (4, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7, scale_8], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf26 = extern_kernels.convolution(buf25, arg32_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf26, (4, 96, 1, 1), (96, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg32_1
            del buf25
            assert_size_stride(arg33_1, (96, ), (1, ), 'input')
            buf27 = buf20; del buf20  # reuse
            # Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7, scale_8, scale_9, input_16], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_14.run(buf27, buf26, arg33_1, 1204224, stream=raw_stream0)
            del arg33_1
            del buf26
            assert_size_stride(arg34_1, (24, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_15, scale_5, scale_6, scale_7, scale_8, scale_9, input_16, input_17], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf28 = extern_kernels.convolution(buf27, arg34_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf28, (4, 24, 56, 56), (75264, 1, 1344, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg34_1
            del buf27
            assert_size_stride_grouped((arg35_1, arg36_1, arg37_1, arg38_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf29 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [input_18], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_15.run(buf29, arg35_1, arg36_1, arg37_1, arg38_1, 301056, stream=raw_stream0)
            del arg35_1
            del arg36_1
            del arg37_1
            del arg38_1
            assert_size_stride(arg39_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_19], Original ATen: [aten.convolution]
            buf30 = extern_kernels.convolution(buf29, arg39_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf30, (4, 144, 56, 56), (451584, 1, 8064, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg39_1
            assert_size_stride_grouped((arg40_1, arg41_1, arg42_1, arg43_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf31 = buf30; del buf30  # reuse
            buf32 = buf31; del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_20, input_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_16.run(buf32, arg40_1, arg41_1, arg42_1, arg43_1, 1806336, stream=raw_stream0)
            del arg40_1
            del arg41_1
            del arg42_1
            del arg43_1
            assert_size_stride(arg44_1, (144, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_21, input_22], Original ATen: [aten.silu, aten.convolution]
            buf33 = extern_kernels.convolution(buf32, arg44_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf33, (4, 144, 56, 56), (451584, 1, 8064, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg44_1
            del buf32
            assert_size_stride_grouped((arg45_1, arg46_1, arg47_1, arg48_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf34 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [input_23], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_17.run(buf34, arg45_1, arg46_1, arg47_1, arg48_1, 1806336, stream=raw_stream0)
            del arg45_1
            del arg46_1
            del arg47_1
            del arg48_1
            buf35 = empty_strided_cuda((4, 144, 1, 1, 25), (3600, 1, 14400, 14400, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_24, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_18.run(buf34, buf35, 14400, 126, stream=raw_stream0)
            buf36 = empty_strided_cuda((4, 144, 1, 1), (144, 1, 576, 576), torch.float32)
            buf37 = reinterpret_tensor(buf36, (4, 144, 1, 1), (144, 1, 1, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [input_24, scale_10], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_19.run(buf37, buf35, 576, 25, stream=raw_stream0)
            del buf35
            assert_size_stride(arg49_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_24, scale_10, scale_11], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf38 = extern_kernels.convolution(buf37, arg49_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf38, (4, 6, 1, 1), (6, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg49_1
            del buf37
            assert_size_stride(arg50_1, (6, ), (1, ), 'input')
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_20.run(buf39, arg50_1, 24, stream=raw_stream0)
            del arg50_1
            assert_size_stride(arg51_1, (144, 6, 1, 1), (6, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12, scale_13], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf40 = extern_kernels.convolution(buf39, arg51_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf40, (4, 144, 1, 1), (144, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            del buf39
            assert_size_stride(arg52_1, (144, ), (1, ), 'input')
            buf41 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12, scale_13, scale_14, input_25], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_21.run(buf41, buf40, arg52_1, 1806336, stream=raw_stream0)
            del arg52_1
            assert_size_stride(arg53_1, (24, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_24, scale_10, scale_11, scale_12, scale_13, scale_14, input_25, input_26], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf42 = extern_kernels.convolution(buf41, arg53_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf42, (4, 24, 56, 56), (75264, 1, 1344, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg53_1
            del buf41
            assert_size_stride_grouped((arg54_1, arg55_1, arg56_1, arg57_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf43 = buf42; del buf42  # reuse
            # Topologically Sorted Source Nodes: [input_27, result], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_22.run(buf43, arg54_1, arg55_1, arg56_1, arg57_1, buf29, 301056, stream=raw_stream0)
            del arg54_1
            del arg55_1
            del arg56_1
            del arg57_1
            del buf29
            assert_size_stride(arg58_1, (144, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_27, result, input_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf44 = extern_kernels.convolution(buf43, arg58_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf44, (4, 144, 56, 56), (451584, 1, 8064, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg58_1
            del buf43
            assert_size_stride_grouped((arg59_1, arg60_1, arg61_1, arg62_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf45 = buf44; del buf44  # reuse
            buf46 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_16.run(buf46, arg59_1, arg60_1, arg61_1, arg62_1, 1806336, stream=raw_stream0)
            del arg59_1
            del arg60_1
            del arg61_1
            del arg62_1
            assert_size_stride(arg63_1, (144, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_30, input_31], Original ATen: [aten.silu, aten.convolution]
            buf47 = extern_kernels.convolution(buf46, arg63_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=144, bias=None)
            assert_tensor_metadata(buf47, (4, 144, 28, 28), (112896, 1, 4032, 144), torch.float32, 'torch.ops.aten.convolution.default')
            del arg63_1
            del buf46
            assert_size_stride_grouped((arg64_1, arg65_1, arg66_1, arg67_1), ((144, ), (144, ), (144, ), (144, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [input_32], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_23.run(buf48, arg64_1, arg65_1, arg66_1, arg67_1, 451584, stream=raw_stream0)
            del arg64_1
            del arg65_1
            del arg66_1
            del arg67_1
            buf49 = empty_strided_cuda((4, 144, 1, 1, 7), (1008, 1, 4032, 4032, 144), torch.float32)
            # Topologically Sorted Source Nodes: [input_33, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_24.run(buf48, buf49, 4032, 112, stream=raw_stream0)
            buf50 = reinterpret_tensor(buf40, (4, 144, 1, 1), (144, 1, 576, 576), 0); del buf40  # reuse
            buf51 = reinterpret_tensor(buf50, (4, 144, 1, 1), (144, 1, 1, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [input_33, scale_15], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_25.run(buf51, buf49, 576, 7, stream=raw_stream0)
            del buf49
            assert_size_stride(arg68_1, (6, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_33, scale_15, scale_16], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf52 = extern_kernels.convolution(buf51, arg68_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf52, (4, 6, 1, 1), (6, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg68_1
            del buf51
            assert_size_stride(arg69_1, (6, ), (1, ), 'input')
            buf53 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [input_33, scale_15, scale_16, scale_17], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_20.run(buf53, arg69_1, 24, stream=raw_stream0)
            del arg69_1
            assert_size_stride(arg70_1, (144, 6, 1, 1), (6, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_33, scale_15, scale_16, scale_17, scale_18], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf54 = extern_kernels.convolution(buf53, arg70_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf54, (4, 144, 1, 1), (144, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg70_1
            del buf53
            assert_size_stride(arg71_1, (144, ), (1, ), 'input')
            buf55 = buf48; del buf48  # reuse
            # Topologically Sorted Source Nodes: [input_33, scale_15, scale_16, scale_17, scale_18, scale_19, input_34], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_26.run(buf55, buf54, arg71_1, 451584, stream=raw_stream0)
            del arg71_1
            del buf54
            assert_size_stride(arg72_1, (40, 144, 1, 1), (144, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_33, scale_15, scale_16, scale_17, scale_18, scale_19, input_34, input_35], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf56 = extern_kernels.convolution(buf55, arg72_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf56, (4, 40, 28, 28), (31360, 1, 1120, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg72_1
            del buf55
            assert_size_stride_grouped((arg73_1, arg74_1, arg75_1, arg76_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf57 = buf56; del buf56  # reuse
            # Topologically Sorted Source Nodes: [input_36], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_27.run(buf57, arg73_1, arg74_1, arg75_1, arg76_1, 125440, stream=raw_stream0)
            del arg73_1
            del arg74_1
            del arg75_1
            del arg76_1
            assert_size_stride(arg77_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_37], Original ATen: [aten.convolution]
            buf58 = extern_kernels.convolution(buf57, arg77_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf58, (4, 240, 28, 28), (188160, 1, 6720, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1, arg81_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf59 = buf58; del buf58  # reuse
            buf60 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [input_38, input_39], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_28.run(buf60, arg78_1, arg79_1, arg80_1, arg81_1, 752640, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            del arg81_1
            assert_size_stride(arg82_1, (240, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_39, input_40], Original ATen: [aten.silu, aten.convolution]
            buf61 = extern_kernels.convolution(buf60, arg82_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf61, (4, 240, 28, 28), (188160, 1, 6720, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            del buf60
            assert_size_stride_grouped((arg83_1, arg84_1, arg85_1, arg86_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf62 = buf61; del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_41], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_29.run(buf62, arg83_1, arg84_1, arg85_1, arg86_1, 752640, stream=raw_stream0)
            del arg83_1
            del arg84_1
            del arg85_1
            del arg86_1
            buf63 = empty_strided_cuda((4, 240, 1, 1, 7), (1680, 1, 6720, 6720, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_42, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_30.run(buf62, buf63, 6720, 112, stream=raw_stream0)
            buf64 = empty_strided_cuda((4, 240, 1, 1), (240, 1, 960, 960), torch.float32)
            buf65 = reinterpret_tensor(buf64, (4, 240, 1, 1), (240, 1, 1, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [input_42, scale_20], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_31.run(buf65, buf63, 960, 7, stream=raw_stream0)
            del buf63
            assert_size_stride(arg87_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, scale_20, scale_21], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf66 = extern_kernels.convolution(buf65, arg87_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf66, (4, 10, 1, 1), (10, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg87_1
            del buf65
            assert_size_stride(arg88_1, (10, ), (1, ), 'input')
            buf67 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_32.run(buf67, arg88_1, 40, stream=raw_stream0)
            del arg88_1
            assert_size_stride(arg89_1, (240, 10, 1, 1), (10, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22, scale_23], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf68 = extern_kernels.convolution(buf67, arg89_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf68, (4, 240, 1, 1), (240, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg89_1
            del buf67
            assert_size_stride(arg90_1, (240, ), (1, ), 'input')
            buf69 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22, scale_23, scale_24, input_43], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_33.run(buf69, buf68, arg90_1, 752640, stream=raw_stream0)
            del arg90_1
            assert_size_stride(arg91_1, (40, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_42, scale_20, scale_21, scale_22, scale_23, scale_24, input_43, input_44], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf70 = extern_kernels.convolution(buf69, arg91_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf70, (4, 40, 28, 28), (31360, 1, 1120, 40), torch.float32, 'torch.ops.aten.convolution.default')
            del arg91_1
            del buf69
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1, arg95_1), ((40, ), (40, ), (40, ), (40, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_45, result_1], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_34.run(buf71, arg92_1, arg93_1, arg94_1, arg95_1, buf57, 125440, stream=raw_stream0)
            del arg92_1
            del arg93_1
            del arg94_1
            del arg95_1
            del buf57
            assert_size_stride(arg96_1, (240, 40, 1, 1), (40, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_45, result_1, input_46], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg96_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf72, (4, 240, 28, 28), (188160, 1, 6720, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg96_1
            del buf71
            assert_size_stride_grouped((arg97_1, arg98_1, arg99_1, arg100_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf73 = buf72; del buf72  # reuse
            buf74 = buf73; del buf73  # reuse
            # Topologically Sorted Source Nodes: [input_47, input_48], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_28.run(buf74, arg97_1, arg98_1, arg99_1, arg100_1, 752640, stream=raw_stream0)
            del arg100_1
            del arg97_1
            del arg98_1
            del arg99_1
            assert_size_stride(arg101_1, (240, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_48, input_49], Original ATen: [aten.silu, aten.convolution]
            buf75 = extern_kernels.convolution(buf74, arg101_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=240, bias=None)
            assert_tensor_metadata(buf75, (4, 240, 14, 14), (47040, 1, 3360, 240), torch.float32, 'torch.ops.aten.convolution.default')
            del arg101_1
            del buf74
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1, arg105_1), ((240, ), (240, ), (240, ), (240, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf76 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [input_50], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf76, arg102_1, arg103_1, arg104_1, arg105_1, 188160, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del arg104_1
            del arg105_1
            buf77 = empty_strided_cuda((4, 240, 1, 1, 2), (480, 1, 1920, 1920, 240), torch.float32)
            # Topologically Sorted Source Nodes: [input_51, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_36.run(buf76, buf77, 1920, 98, stream=raw_stream0)
            buf78 = reinterpret_tensor(buf68, (4, 240, 1, 1), (240, 1, 960, 960), 0); del buf68  # reuse
            buf79 = reinterpret_tensor(buf78, (4, 240, 1, 1), (240, 1, 1, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [input_51, scale_25], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_37.run(buf79, buf77, 960, 2, stream=raw_stream0)
            assert_size_stride(arg106_1, (10, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_51, scale_25, scale_26], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf80 = extern_kernels.convolution(buf79, arg106_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf80, (4, 10, 1, 1), (10, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg106_1
            del buf79
            assert_size_stride(arg107_1, (10, ), (1, ), 'input')
            buf81 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [input_51, scale_25, scale_26, scale_27], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_32.run(buf81, arg107_1, 40, stream=raw_stream0)
            del arg107_1
            assert_size_stride(arg108_1, (240, 10, 1, 1), (10, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_51, scale_25, scale_26, scale_27, scale_28], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf82 = extern_kernels.convolution(buf81, arg108_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf82, (4, 240, 1, 1), (240, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg108_1
            del buf81
            assert_size_stride(arg109_1, (240, ), (1, ), 'input')
            buf83 = buf76; del buf76  # reuse
            # Topologically Sorted Source Nodes: [input_51, scale_25, scale_26, scale_27, scale_28, scale_29, input_52], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_38.run(buf83, buf82, arg109_1, 188160, stream=raw_stream0)
            del arg109_1
            del buf82
            assert_size_stride(arg110_1, (80, 240, 1, 1), (240, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_51, scale_25, scale_26, scale_27, scale_28, scale_29, input_52, input_53], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf84 = extern_kernels.convolution(buf83, arg110_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf84, (4, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg110_1
            del buf83
            assert_size_stride_grouped((arg111_1, arg112_1, arg113_1, arg114_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf85 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [input_54], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_39.run(buf85, arg111_1, arg112_1, arg113_1, arg114_1, 62720, stream=raw_stream0)
            del arg111_1
            del arg112_1
            del arg113_1
            del arg114_1
            assert_size_stride(arg115_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_55], Original ATen: [aten.convolution]
            buf86 = extern_kernels.convolution(buf85, arg115_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf86, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg115_1
            assert_size_stride_grouped((arg116_1, arg117_1, arg118_1, arg119_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf87 = buf86; del buf86  # reuse
            buf88 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_40.run(buf88, arg116_1, arg117_1, arg118_1, arg119_1, 376320, stream=raw_stream0)
            del arg116_1
            del arg117_1
            del arg118_1
            del arg119_1
            assert_size_stride(arg120_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_57, input_58], Original ATen: [aten.silu, aten.convolution]
            buf89 = extern_kernels.convolution(buf88, arg120_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf89, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg120_1
            del buf88
            assert_size_stride_grouped((arg121_1, arg122_1, arg123_1, arg124_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf90 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [input_59], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_41.run(buf90, arg121_1, arg122_1, arg123_1, arg124_1, 376320, stream=raw_stream0)
            del arg121_1
            del arg122_1
            del arg123_1
            del arg124_1
            buf91 = empty_strided_cuda((4, 480, 1, 1, 2), (960, 1, 3840, 3840, 480), torch.float32)
            # Topologically Sorted Source Nodes: [input_60, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_42.run(buf90, buf91, 3840, 98, stream=raw_stream0)
            buf92 = reinterpret_tensor(buf77, (4, 480, 1, 1), (480, 1, 1920, 1920), 0); del buf77  # reuse
            buf93 = reinterpret_tensor(buf92, (4, 480, 1, 1), (480, 1, 1, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [input_60, scale_30], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_43.run(buf93, buf91, 1920, 2, stream=raw_stream0)
            assert_size_stride(arg125_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60, scale_30, scale_31], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf94 = extern_kernels.convolution(buf93, arg125_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf94, (4, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg125_1
            del buf93
            assert_size_stride(arg126_1, (20, ), (1, ), 'input')
            buf95 = buf94; del buf94  # reuse
            # Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_44.run(buf95, arg126_1, 80, stream=raw_stream0)
            del arg126_1
            assert_size_stride(arg127_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32, scale_33], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf96 = extern_kernels.convolution(buf95, arg127_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf96, (4, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg127_1
            del buf95
            assert_size_stride(arg128_1, (480, ), (1, ), 'input')
            buf97 = buf90; del buf90  # reuse
            # Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32, scale_33, scale_34, input_61], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_45.run(buf97, buf96, arg128_1, 376320, stream=raw_stream0)
            del arg128_1
            assert_size_stride(arg129_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60, scale_30, scale_31, scale_32, scale_33, scale_34, input_61, input_62], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf98 = extern_kernels.convolution(buf97, arg129_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf98, (4, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg129_1
            del buf97
            assert_size_stride_grouped((arg130_1, arg131_1, arg132_1, arg133_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [input_63, result_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_46.run(buf99, arg130_1, arg131_1, arg132_1, arg133_1, buf85, 62720, stream=raw_stream0)
            del arg130_1
            del arg131_1
            del arg132_1
            del arg133_1
            del buf85
            assert_size_stride(arg134_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_64], Original ATen: [aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg134_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf100, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg134_1
            assert_size_stride_grouped((arg135_1, arg136_1, arg137_1, arg138_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf100; del buf100  # reuse
            buf102 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [input_65, input_66], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_40.run(buf102, arg135_1, arg136_1, arg137_1, arg138_1, 376320, stream=raw_stream0)
            del arg135_1
            del arg136_1
            del arg137_1
            del arg138_1
            assert_size_stride(arg139_1, (480, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_66, input_67], Original ATen: [aten.silu, aten.convolution]
            buf103 = extern_kernels.convolution(buf102, arg139_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf103, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg139_1
            del buf102
            assert_size_stride_grouped((arg140_1, arg141_1, arg142_1, arg143_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf104 = buf103; del buf103  # reuse
            # Topologically Sorted Source Nodes: [input_68], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_41.run(buf104, arg140_1, arg141_1, arg142_1, arg143_1, 376320, stream=raw_stream0)
            del arg140_1
            del arg141_1
            del arg142_1
            del arg143_1
            buf105 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [input_69, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_42.run(buf104, buf105, 3840, 98, stream=raw_stream0)
            buf106 = reinterpret_tensor(buf96, (4, 480, 1, 1), (480, 1, 1920, 1920), 0); del buf96  # reuse
            buf107 = reinterpret_tensor(buf106, (4, 480, 1, 1), (480, 1, 1, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [input_69, scale_35], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_43.run(buf107, buf105, 1920, 2, stream=raw_stream0)
            assert_size_stride(arg144_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, scale_35, scale_36], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf108 = extern_kernels.convolution(buf107, arg144_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf108, (4, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg144_1
            del buf107
            assert_size_stride(arg145_1, (20, ), (1, ), 'input')
            buf109 = buf108; del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_69, scale_35, scale_36, scale_37], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_44.run(buf109, arg145_1, 80, stream=raw_stream0)
            del arg145_1
            assert_size_stride(arg146_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, scale_35, scale_36, scale_37, scale_38], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf110 = extern_kernels.convolution(buf109, arg146_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf110, (4, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg146_1
            del buf109
            assert_size_stride(arg147_1, (480, ), (1, ), 'input')
            buf111 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [input_69, scale_35, scale_36, scale_37, scale_38, scale_39, input_70], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_45.run(buf111, buf110, arg147_1, 376320, stream=raw_stream0)
            del arg147_1
            assert_size_stride(arg148_1, (80, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_69, scale_35, scale_36, scale_37, scale_38, scale_39, input_70, input_71], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf112 = extern_kernels.convolution(buf111, arg148_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf112, (4, 80, 14, 14), (15680, 1, 1120, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg148_1
            del buf111
            assert_size_stride_grouped((arg149_1, arg150_1, arg151_1, arg152_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf113 = buf112; del buf112  # reuse
            # Topologically Sorted Source Nodes: [input_72, result_3], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_46.run(buf113, arg149_1, arg150_1, arg151_1, arg152_1, buf99, 62720, stream=raw_stream0)
            del arg149_1
            del arg150_1
            del arg151_1
            del arg152_1
            del buf99
            assert_size_stride(arg153_1, (480, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_72, result_3, input_73], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf114 = extern_kernels.convolution(buf113, arg153_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf114, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg153_1
            del buf113
            assert_size_stride_grouped((arg154_1, arg155_1, arg156_1, arg157_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf115 = buf114; del buf114  # reuse
            buf116 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_40.run(buf116, arg154_1, arg155_1, arg156_1, arg157_1, 376320, stream=raw_stream0)
            del arg154_1
            del arg155_1
            del arg156_1
            del arg157_1
            assert_size_stride(arg158_1, (480, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_75, input_76], Original ATen: [aten.silu, aten.convolution]
            buf117 = extern_kernels.convolution(buf116, arg158_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=480, bias=None)
            assert_tensor_metadata(buf117, (4, 480, 14, 14), (94080, 1, 6720, 480), torch.float32, 'torch.ops.aten.convolution.default')
            del arg158_1
            del buf116
            assert_size_stride_grouped((arg159_1, arg160_1, arg161_1, arg162_1), ((480, ), (480, ), (480, ), (480, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf118 = buf117; del buf117  # reuse
            # Topologically Sorted Source Nodes: [input_77], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_41.run(buf118, arg159_1, arg160_1, arg161_1, arg162_1, 376320, stream=raw_stream0)
            del arg159_1
            del arg160_1
            del arg161_1
            del arg162_1
            buf119 = buf105; del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_78, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_42.run(buf118, buf119, 3840, 98, stream=raw_stream0)
            buf120 = reinterpret_tensor(buf110, (4, 480, 1, 1), (480, 1, 1920, 1920), 0); del buf110  # reuse
            buf121 = reinterpret_tensor(buf120, (4, 480, 1, 1), (480, 1, 1, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [input_78, scale_40], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_43.run(buf121, buf119, 1920, 2, stream=raw_stream0)
            del buf119
            assert_size_stride(arg163_1, (20, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_78, scale_40, scale_41], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf122 = extern_kernels.convolution(buf121, arg163_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf122, (4, 20, 1, 1), (20, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg163_1
            del buf121
            assert_size_stride(arg164_1, (20, ), (1, ), 'input')
            buf123 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_78, scale_40, scale_41, scale_42], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_44.run(buf123, arg164_1, 80, stream=raw_stream0)
            del arg164_1
            assert_size_stride(arg165_1, (480, 20, 1, 1), (20, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_78, scale_40, scale_41, scale_42, scale_43], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf124 = extern_kernels.convolution(buf123, arg165_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf124, (4, 480, 1, 1), (480, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg165_1
            del buf123
            assert_size_stride(arg166_1, (480, ), (1, ), 'input')
            buf125 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [input_78, scale_40, scale_41, scale_42, scale_43, scale_44, input_79], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_45.run(buf125, buf124, arg166_1, 376320, stream=raw_stream0)
            del arg166_1
            del buf124
            assert_size_stride(arg167_1, (112, 480, 1, 1), (480, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_78, scale_40, scale_41, scale_42, scale_43, scale_44, input_79, input_80], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf126 = extern_kernels.convolution(buf125, arg167_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf126, (4, 112, 14, 14), (21952, 1, 1568, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg167_1
            del buf125
            assert_size_stride_grouped((arg168_1, arg169_1, arg170_1, arg171_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf127 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [input_81], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_47.run(buf127, arg168_1, arg169_1, arg170_1, arg171_1, 87808, stream=raw_stream0)
            del arg168_1
            del arg169_1
            del arg170_1
            del arg171_1
            assert_size_stride(arg172_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_82], Original ATen: [aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg172_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf128, (4, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg172_1
            assert_size_stride_grouped((arg173_1, arg174_1, arg175_1, arg176_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf129 = buf128; del buf128  # reuse
            buf130 = buf129; del buf129  # reuse
            # Topologically Sorted Source Nodes: [input_83, input_84], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_48.run(buf130, arg173_1, arg174_1, arg175_1, arg176_1, 526848, stream=raw_stream0)
            del arg173_1
            del arg174_1
            del arg175_1
            del arg176_1
            assert_size_stride(arg177_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_84, input_85], Original ATen: [aten.silu, aten.convolution]
            buf131 = extern_kernels.convolution(buf130, arg177_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf131, (4, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg177_1
            del buf130
            assert_size_stride_grouped((arg178_1, arg179_1, arg180_1, arg181_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf132 = buf131; del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_86], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_49.run(buf132, arg178_1, arg179_1, arg180_1, arg181_1, 526848, stream=raw_stream0)
            del arg178_1
            del arg179_1
            del arg180_1
            del arg181_1
            buf133 = empty_strided_cuda((4, 672, 1, 1, 2), (1344, 1, 5376, 5376, 672), torch.float32)
            # Topologically Sorted Source Nodes: [input_87, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_50.run(buf132, buf133, 5376, 98, stream=raw_stream0)
            buf134 = empty_strided_cuda((4, 672, 1, 1), (672, 1, 2688, 2688), torch.float32)
            buf135 = reinterpret_tensor(buf134, (4, 672, 1, 1), (672, 1, 1, 1), 0); del buf134  # reuse
            # Topologically Sorted Source Nodes: [input_87, scale_45], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_51.run(buf135, buf133, 2688, 2, stream=raw_stream0)
            assert_size_stride(arg182_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_87, scale_45, scale_46], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf136 = extern_kernels.convolution(buf135, arg182_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf136, (4, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg182_1
            del buf135
            assert_size_stride(arg183_1, (28, ), (1, ), 'input')
            buf137 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_52.run(buf137, arg183_1, 112, stream=raw_stream0)
            del arg183_1
            assert_size_stride(arg184_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47, scale_48], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf138 = extern_kernels.convolution(buf137, arg184_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf138, (4, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg184_1
            del buf137
            assert_size_stride(arg185_1, (672, ), (1, ), 'input')
            buf139 = buf132; del buf132  # reuse
            # Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47, scale_48, scale_49, input_88], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_53.run(buf139, buf138, arg185_1, 526848, stream=raw_stream0)
            del arg185_1
            assert_size_stride(arg186_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_87, scale_45, scale_46, scale_47, scale_48, scale_49, input_88, input_89], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf140 = extern_kernels.convolution(buf139, arg186_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf140, (4, 112, 14, 14), (21952, 1, 1568, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg186_1
            del buf139
            assert_size_stride_grouped((arg187_1, arg188_1, arg189_1, arg190_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf141 = buf140; del buf140  # reuse
            # Topologically Sorted Source Nodes: [input_90, result_4], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_54.run(buf141, arg187_1, arg188_1, arg189_1, arg190_1, buf127, 87808, stream=raw_stream0)
            del arg187_1
            del arg188_1
            del arg189_1
            del arg190_1
            del buf127
            assert_size_stride(arg191_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_91], Original ATen: [aten.convolution]
            buf142 = extern_kernels.convolution(buf141, arg191_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf142, (4, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg191_1
            assert_size_stride_grouped((arg192_1, arg193_1, arg194_1, arg195_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf143 = buf142; del buf142  # reuse
            buf144 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [input_92, input_93], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_48.run(buf144, arg192_1, arg193_1, arg194_1, arg195_1, 526848, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del arg194_1
            del arg195_1
            assert_size_stride(arg196_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_93, input_94], Original ATen: [aten.silu, aten.convolution]
            buf145 = extern_kernels.convolution(buf144, arg196_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf145, (4, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg196_1
            del buf144
            assert_size_stride_grouped((arg197_1, arg198_1, arg199_1, arg200_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf146 = buf145; del buf145  # reuse
            # Topologically Sorted Source Nodes: [input_95], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_49.run(buf146, arg197_1, arg198_1, arg199_1, arg200_1, 526848, stream=raw_stream0)
            del arg197_1
            del arg198_1
            del arg199_1
            del arg200_1
            buf147 = buf133; del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_96, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_mean_silu_50.run(buf146, buf147, 5376, 98, stream=raw_stream0)
            buf148 = reinterpret_tensor(buf138, (4, 672, 1, 1), (672, 1, 2688, 2688), 0); del buf138  # reuse
            buf149 = reinterpret_tensor(buf148, (4, 672, 1, 1), (672, 1, 1, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [input_96, scale_50], Original ATen: [aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_silu_51.run(buf149, buf147, 2688, 2, stream=raw_stream0)
            del buf147
            assert_size_stride(arg201_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_96, scale_50, scale_51], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf150 = extern_kernels.convolution(buf149, arg201_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf150, (4, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg201_1
            del buf149
            assert_size_stride(arg202_1, (28, ), (1, ), 'input')
            buf151 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [input_96, scale_50, scale_51, scale_52], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_52.run(buf151, arg202_1, 112, stream=raw_stream0)
            del arg202_1
            assert_size_stride(arg203_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_96, scale_50, scale_51, scale_52, scale_53], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf152 = extern_kernels.convolution(buf151, arg203_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf152, (4, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg203_1
            del buf151
            assert_size_stride(arg204_1, (672, ), (1, ), 'input')
            buf153 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [input_96, scale_50, scale_51, scale_52, scale_53, scale_54, input_97], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_53.run(buf153, buf152, arg204_1, 526848, stream=raw_stream0)
            del arg204_1
            assert_size_stride(arg205_1, (112, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_96, scale_50, scale_51, scale_52, scale_53, scale_54, input_97, input_98], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf154 = extern_kernels.convolution(buf153, arg205_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf154, (4, 112, 14, 14), (21952, 1, 1568, 112), torch.float32, 'torch.ops.aten.convolution.default')
            del arg205_1
            del buf153
            assert_size_stride_grouped((arg206_1, arg207_1, arg208_1, arg209_1), ((112, ), (112, ), (112, ), (112, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf155 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [input_99, result_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_54.run(buf155, arg206_1, arg207_1, arg208_1, arg209_1, buf141, 87808, stream=raw_stream0)
            del arg206_1
            del arg207_1
            del arg208_1
            del arg209_1
            del buf141
            assert_size_stride(arg210_1, (672, 112, 1, 1), (112, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_99, result_5, input_100], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf156 = extern_kernels.convolution(buf155, arg210_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf156, (4, 672, 14, 14), (131712, 1, 9408, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg210_1
            del buf155
            assert_size_stride_grouped((arg211_1, arg212_1, arg213_1, arg214_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf157 = buf156; del buf156  # reuse
            buf158 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [input_101, input_102], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_48.run(buf158, arg211_1, arg212_1, arg213_1, arg214_1, 526848, stream=raw_stream0)
            del arg211_1
            del arg212_1
            del arg213_1
            del arg214_1
            assert_size_stride(arg215_1, (672, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102, input_103], Original ATen: [aten.silu, aten.convolution]
            buf159 = extern_kernels.convolution(buf158, arg215_1, stride=(2, 2), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=672, bias=None)
            assert_tensor_metadata(buf159, (4, 672, 7, 7), (32928, 1, 4704, 672), torch.float32, 'torch.ops.aten.convolution.default')
            del arg215_1
            del buf158
            assert_size_stride_grouped((arg216_1, arg217_1, arg218_1, arg219_1), ((672, ), (672, ), (672, ), (672, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf160 = buf159; del buf159  # reuse
            buf161 = reinterpret_tensor(buf152, (4, 672, 1, 1), (672, 1, 2688, 2688), 0); del buf152  # reuse
            buf162 = reinterpret_tensor(buf161, (4, 672, 1, 1), (672, 1, 1, 1), 0); del buf161  # reuse
            # Topologically Sorted Source Nodes: [input_104, input_105, scale_55], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_55.run(buf160, buf162, arg216_1, arg217_1, arg218_1, arg219_1, 2688, 49, stream=raw_stream0)
            del arg216_1
            del arg217_1
            del arg218_1
            del arg219_1
            assert_size_stride(arg220_1, (28, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, scale_55, scale_56], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf163 = extern_kernels.convolution(buf162, arg220_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf163, (4, 28, 1, 1), (28, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg220_1
            del buf162
            assert_size_stride(arg221_1, (28, ), (1, ), 'input')
            buf164 = buf163; del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_105, scale_55, scale_56, scale_57], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_52.run(buf164, arg221_1, 112, stream=raw_stream0)
            del arg221_1
            assert_size_stride(arg222_1, (672, 28, 1, 1), (28, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, scale_55, scale_56, scale_57, scale_58], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf165 = extern_kernels.convolution(buf164, arg222_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf165, (4, 672, 1, 1), (672, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg222_1
            del buf164
            assert_size_stride(arg223_1, (672, ), (1, ), 'input')
            buf166 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [input_105, scale_55, scale_56, scale_57, scale_58, scale_59, input_106], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_56.run(buf166, buf165, arg223_1, 131712, stream=raw_stream0)
            del arg223_1
            del buf165
            assert_size_stride(arg224_1, (192, 672, 1, 1), (672, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_105, scale_55, scale_56, scale_57, scale_58, scale_59, input_106, input_107], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf167 = extern_kernels.convolution(buf166, arg224_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf167, (4, 192, 7, 7), (9408, 1, 1344, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg224_1
            del buf166
            assert_size_stride_grouped((arg225_1, arg226_1, arg227_1, arg228_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf168 = buf167; del buf167  # reuse
            # Topologically Sorted Source Nodes: [input_108], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_57.run(buf168, arg225_1, arg226_1, arg227_1, arg228_1, 37632, stream=raw_stream0)
            del arg225_1
            del arg226_1
            del arg227_1
            del arg228_1
            assert_size_stride(arg229_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_109], Original ATen: [aten.convolution]
            buf169 = extern_kernels.convolution(buf168, arg229_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf169, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg229_1
            assert_size_stride_grouped((arg230_1, arg231_1, arg232_1, arg233_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf170 = buf169; del buf169  # reuse
            buf171 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [input_110, input_111], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_58.run(buf171, arg230_1, arg231_1, arg232_1, arg233_1, 225792, stream=raw_stream0)
            del arg230_1
            del arg231_1
            del arg232_1
            del arg233_1
            assert_size_stride(arg234_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_111, input_112], Original ATen: [aten.silu, aten.convolution]
            buf172 = extern_kernels.convolution(buf171, arg234_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf172, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg234_1
            del buf171
            assert_size_stride_grouped((arg235_1, arg236_1, arg237_1, arg238_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf173 = buf172; del buf172  # reuse
            buf174 = empty_strided_cuda((4, 1152, 1, 1), (1152, 1, 4608, 4608), torch.float32)
            buf175 = reinterpret_tensor(buf174, (4, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [input_113, input_114, scale_60], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59.run(buf173, buf175, arg235_1, arg236_1, arg237_1, arg238_1, 4608, 49, stream=raw_stream0)
            del arg235_1
            del arg236_1
            del arg237_1
            del arg238_1
            assert_size_stride(arg239_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114, scale_60, scale_61], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf176 = extern_kernels.convolution(buf175, arg239_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf176, (4, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg239_1
            del buf175
            assert_size_stride(arg240_1, (48, ), (1, ), 'input')
            buf177 = buf176; del buf176  # reuse
            # Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_60.run(buf177, arg240_1, 192, stream=raw_stream0)
            del arg240_1
            assert_size_stride(arg241_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62, scale_63], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf178 = extern_kernels.convolution(buf177, arg241_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf178, (4, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg241_1
            del buf177
            assert_size_stride(arg242_1, (1152, ), (1, ), 'input')
            buf179 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62, scale_63, scale_64, input_115], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_61.run(buf179, buf178, arg242_1, 225792, stream=raw_stream0)
            del arg242_1
            assert_size_stride(arg243_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_114, scale_60, scale_61, scale_62, scale_63, scale_64, input_115, input_116], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf180 = extern_kernels.convolution(buf179, arg243_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf180, (4, 192, 7, 7), (9408, 1, 1344, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg243_1
            del buf179
            assert_size_stride_grouped((arg244_1, arg245_1, arg246_1, arg247_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf181 = buf180; del buf180  # reuse
            # Topologically Sorted Source Nodes: [input_117, result_6], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_62.run(buf181, arg244_1, arg245_1, arg246_1, arg247_1, buf168, 37632, stream=raw_stream0)
            del arg244_1
            del arg245_1
            del arg246_1
            del arg247_1
            del buf168
            assert_size_stride(arg248_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_118], Original ATen: [aten.convolution]
            buf182 = extern_kernels.convolution(buf181, arg248_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf182, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg248_1
            assert_size_stride_grouped((arg249_1, arg250_1, arg251_1, arg252_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf183 = buf182; del buf182  # reuse
            buf184 = buf183; del buf183  # reuse
            # Topologically Sorted Source Nodes: [input_119, input_120], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_58.run(buf184, arg249_1, arg250_1, arg251_1, arg252_1, 225792, stream=raw_stream0)
            del arg249_1
            del arg250_1
            del arg251_1
            del arg252_1
            assert_size_stride(arg253_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_120, input_121], Original ATen: [aten.silu, aten.convolution]
            buf185 = extern_kernels.convolution(buf184, arg253_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf185, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg253_1
            del buf184
            assert_size_stride_grouped((arg254_1, arg255_1, arg256_1, arg257_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf186 = buf185; del buf185  # reuse
            buf187 = reinterpret_tensor(buf178, (4, 1152, 1, 1), (1152, 1, 4608, 4608), 0); del buf178  # reuse
            buf188 = reinterpret_tensor(buf187, (4, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_122, input_123, scale_65], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59.run(buf186, buf188, arg254_1, arg255_1, arg256_1, arg257_1, 4608, 49, stream=raw_stream0)
            del arg254_1
            del arg255_1
            del arg256_1
            del arg257_1
            assert_size_stride(arg258_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123, scale_65, scale_66], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf189 = extern_kernels.convolution(buf188, arg258_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf189, (4, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg258_1
            del buf188
            assert_size_stride(arg259_1, (48, ), (1, ), 'input')
            buf190 = buf189; del buf189  # reuse
            # Topologically Sorted Source Nodes: [input_123, scale_65, scale_66, scale_67], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_60.run(buf190, arg259_1, 192, stream=raw_stream0)
            del arg259_1
            assert_size_stride(arg260_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123, scale_65, scale_66, scale_67, scale_68], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf191 = extern_kernels.convolution(buf190, arg260_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf191, (4, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg260_1
            del buf190
            assert_size_stride(arg261_1, (1152, ), (1, ), 'input')
            buf192 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_123, scale_65, scale_66, scale_67, scale_68, scale_69, input_124], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_61.run(buf192, buf191, arg261_1, 225792, stream=raw_stream0)
            del arg261_1
            assert_size_stride(arg262_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_123, scale_65, scale_66, scale_67, scale_68, scale_69, input_124, input_125], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf193 = extern_kernels.convolution(buf192, arg262_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf193, (4, 192, 7, 7), (9408, 1, 1344, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg262_1
            del buf192
            assert_size_stride_grouped((arg263_1, arg264_1, arg265_1, arg266_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf194 = buf193; del buf193  # reuse
            # Topologically Sorted Source Nodes: [input_126, result_7], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_62.run(buf194, arg263_1, arg264_1, arg265_1, arg266_1, buf181, 37632, stream=raw_stream0)
            del arg263_1
            del arg264_1
            del arg265_1
            del arg266_1
            del buf181
            assert_size_stride(arg267_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_127], Original ATen: [aten.convolution]
            buf195 = extern_kernels.convolution(buf194, arg267_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf195, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg267_1
            assert_size_stride_grouped((arg268_1, arg269_1, arg270_1, arg271_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf196 = buf195; del buf195  # reuse
            buf197 = buf196; del buf196  # reuse
            # Topologically Sorted Source Nodes: [input_128, input_129], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_58.run(buf197, arg268_1, arg269_1, arg270_1, arg271_1, 225792, stream=raw_stream0)
            del arg268_1
            del arg269_1
            del arg270_1
            del arg271_1
            assert_size_stride(arg272_1, (1152, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [input_129, input_130], Original ATen: [aten.silu, aten.convolution]
            buf198 = extern_kernels.convolution(buf197, arg272_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf198, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg272_1
            del buf197
            assert_size_stride_grouped((arg273_1, arg274_1, arg275_1, arg276_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf199 = buf198; del buf198  # reuse
            buf200 = reinterpret_tensor(buf191, (4, 1152, 1, 1), (1152, 1, 4608, 4608), 0); del buf191  # reuse
            buf201 = reinterpret_tensor(buf200, (4, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [input_131, input_132, scale_70], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59.run(buf199, buf201, arg273_1, arg274_1, arg275_1, arg276_1, 4608, 49, stream=raw_stream0)
            del arg273_1
            del arg274_1
            del arg275_1
            del arg276_1
            assert_size_stride(arg277_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132, scale_70, scale_71], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf202 = extern_kernels.convolution(buf201, arg277_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf202, (4, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg277_1
            del buf201
            assert_size_stride(arg278_1, (48, ), (1, ), 'input')
            buf203 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [input_132, scale_70, scale_71, scale_72], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_60.run(buf203, arg278_1, 192, stream=raw_stream0)
            del arg278_1
            assert_size_stride(arg279_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132, scale_70, scale_71, scale_72, scale_73], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf204 = extern_kernels.convolution(buf203, arg279_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf204, (4, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg279_1
            del buf203
            assert_size_stride(arg280_1, (1152, ), (1, ), 'input')
            buf205 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [input_132, scale_70, scale_71, scale_72, scale_73, scale_74, input_133], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_61.run(buf205, buf204, arg280_1, 225792, stream=raw_stream0)
            del arg280_1
            assert_size_stride(arg281_1, (192, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_132, scale_70, scale_71, scale_72, scale_73, scale_74, input_133, input_134], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf206 = extern_kernels.convolution(buf205, arg281_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf206, (4, 192, 7, 7), (9408, 1, 1344, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg281_1
            del buf205
            assert_size_stride_grouped((arg282_1, arg283_1, arg284_1, arg285_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf207 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [input_135, result_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_62.run(buf207, arg282_1, arg283_1, arg284_1, arg285_1, buf194, 37632, stream=raw_stream0)
            del arg282_1
            del arg283_1
            del arg284_1
            del arg285_1
            del buf194
            assert_size_stride(arg286_1, (1152, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_135, result_8, input_136], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf208 = extern_kernels.convolution(buf207, arg286_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf208, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg286_1
            del buf207
            assert_size_stride_grouped((arg287_1, arg288_1, arg289_1, arg290_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf209 = buf208; del buf208  # reuse
            buf210 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [input_137, input_138], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_58.run(buf210, arg287_1, arg288_1, arg289_1, arg290_1, 225792, stream=raw_stream0)
            del arg287_1
            del arg288_1
            del arg289_1
            del arg290_1
            assert_size_stride(arg291_1, (1152, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_138, input_139], Original ATen: [aten.silu, aten.convolution]
            buf211 = extern_kernels.convolution(buf210, arg291_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1152, bias=None)
            assert_tensor_metadata(buf211, (4, 1152, 7, 7), (56448, 1, 8064, 1152), torch.float32, 'torch.ops.aten.convolution.default')
            del arg291_1
            del buf210
            assert_size_stride_grouped((arg292_1, arg293_1, arg294_1, arg295_1), ((1152, ), (1152, ), (1152, ), (1152, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf212 = buf211; del buf211  # reuse
            buf213 = reinterpret_tensor(buf204, (4, 1152, 1, 1), (1152, 1, 4608, 4608), 0); del buf204  # reuse
            buf214 = reinterpret_tensor(buf213, (4, 1152, 1, 1), (1152, 1, 1, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [input_140, input_141, scale_75], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_59.run(buf212, buf214, arg292_1, arg293_1, arg294_1, arg295_1, 4608, 49, stream=raw_stream0)
            del arg292_1
            del arg293_1
            del arg294_1
            del arg295_1
            assert_size_stride(arg296_1, (48, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141, scale_75, scale_76], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf215 = extern_kernels.convolution(buf214, arg296_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf215, (4, 48, 1, 1), (48, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg296_1
            del buf214
            assert_size_stride(arg297_1, (48, ), (1, ), 'input')
            buf216 = buf215; del buf215  # reuse
            # Topologically Sorted Source Nodes: [input_141, scale_75, scale_76, scale_77], Original ATen: [aten.silu, aten.mean, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_silu_60.run(buf216, arg297_1, 192, stream=raw_stream0)
            del arg297_1
            assert_size_stride(arg298_1, (1152, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141, scale_75, scale_76, scale_77, scale_78], Original ATen: [aten.silu, aten.mean, aten.convolution]
            buf217 = extern_kernels.convolution(buf216, arg298_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf217, (4, 1152, 1, 1), (1152, 1, 1, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg298_1
            del buf216
            assert_size_stride(arg299_1, (1152, ), (1, ), 'input')
            buf218 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [input_141, scale_75, scale_76, scale_77, scale_78, scale_79, input_142], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_mean_mul_sigmoid_silu_61.run(buf218, buf217, arg299_1, 225792, stream=raw_stream0)
            del arg299_1
            del buf217
            assert_size_stride(arg300_1, (320, 1152, 1, 1), (1152, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_141, scale_75, scale_76, scale_77, scale_78, scale_79, input_142, input_143], Original ATen: [aten.silu, aten.mean, aten.convolution, aten.sigmoid, aten.mul]
            buf219 = extern_kernels.convolution(buf218, arg300_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf219, (4, 320, 7, 7), (15680, 1, 2240, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg300_1
            del buf218
            assert_size_stride_grouped((arg301_1, arg302_1, arg303_1, arg304_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf220 = buf219; del buf219  # reuse
            # Topologically Sorted Source Nodes: [input_144], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_63.run(buf220, arg301_1, arg302_1, arg303_1, arg304_1, 62720, stream=raw_stream0)
            del arg301_1
            del arg302_1
            del arg303_1
            del arg304_1
            assert_size_stride(arg305_1, (1280, 320, 1, 1), (320, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [input_144, input_145], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf221 = extern_kernels.convolution(buf220, arg305_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf221, (4, 1280, 7, 7), (62720, 1, 8960, 1280), torch.float32, 'torch.ops.aten.convolution.default')
            del arg305_1
            del buf220
            assert_size_stride_grouped((arg306_1, arg307_1, arg308_1, arg309_1), ((1280, ), (1280, ), (1280, ), (1280, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf222 = buf221; del buf221  # reuse
            buf223 = empty_strided_cuda((4, 1280, 1, 1), (1280, 1, 5120, 5120), torch.float32)
            buf224 = buf223; del buf223  # reuse
            # Topologically Sorted Source Nodes: [input_146, input_147, x], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_64.run(buf222, buf224, arg306_1, arg307_1, arg308_1, arg309_1, 5120, 49, stream=raw_stream0)
            del arg306_1
            del arg307_1
            del arg308_1
            del arg309_1
            del buf222
            assert_size_stride_grouped((arg311_1, arg310_1), ((1000, ), (1000, 1280)), ((1, ), (1280, 1)), 'input')
            buf225 = empty_strided_cuda((4, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_147, x, x_1, input_149], Original ATen: [aten.silu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg311_1, reinterpret_tensor(buf224, (4, 1280), (1280, 1), 0), reinterpret_tensor(arg310_1, (1280, 1000), (1, 1280), 0), alpha=1, beta=1, out=buf225)
            del arg310_1
            del arg311_1
            del buf224
        return (buf225, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((4, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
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
    arg20_1 = rand_strided((96, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((4, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((4, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((96, 4, 1, 1), (4, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((24, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((144, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((144, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((6, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((6, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((144, 6, 1, 1), (6, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((24, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((144, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((144, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((6, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((6, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((144, 6, 1, 1), (6, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((40, 144, 1, 1), (144, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((240, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((10, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((10, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((240, 10, 1, 1), (10, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((40, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((40, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((240, 40, 1, 1), (40, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((240, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((10, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((10, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((240, 10, 1, 1), (10, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((80, 240, 1, 1), (240, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((80, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((480, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((80, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((480, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((480, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((20, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((20, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((480, 20, 1, 1), (20, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((480, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((112, 480, 1, 1), (480, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((112, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((112, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((672, 112, 1, 1), (112, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((672, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((28, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((28, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((672, 28, 1, 1), (28, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((192, 672, 1, 1), (672, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((1152, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg280_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg281_1 = rand_strided((192, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg282_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg283_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg284_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg285_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg286_1 = rand_strided((1152, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg287_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg288_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg289_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg290_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg291_1 = rand_strided((1152, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg292_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg293_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg294_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg295_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg296_1 = rand_strided((48, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg297_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg298_1 = rand_strided((1152, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg299_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg300_1 = rand_strided((320, 1152, 1, 1), (1152, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg301_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg302_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg303_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg304_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg305_1 = rand_strided((1280, 320, 1, 1), (320, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg306_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg307_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg308_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg309_1 = rand_strided((1280, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg310_1 = rand_strided((1000, 1280), (1280, 1), device='cuda:0', dtype=torch.float32)
    arg311_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1, arg280_1, arg281_1, arg282_1, arg283_1, arg284_1, arg285_1, arg286_1, arg287_1, arg288_1, arg289_1, arg290_1, arg291_1, arg292_1, arg293_1, arg294_1, arg295_1, arg296_1, arg297_1, arg298_1, arg299_1, arg300_1, arg301_1, arg302_1, arg303_1, arg304_1, arg305_1, arg306_1, arg307_1, arg308_1, arg309_1, arg310_1, arg311_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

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


# kernel path: /workspace/work/survey/cache/by/cbydqkwhtkjvgvytqjorm3mdjn452uemjbplzleyuqrwn5ru5wj5.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg1_1 : Tensor "f32[1, 3, 256, 256][196608, 65536, 256, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %convolution : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 589824, 'x': 786432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3
    xnumel = 65536
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 65536*y0), ymask)
    tl.store(out_ptr0 + (y0 + 3*x1), tmp0, ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/42/c42rcdpi6vb6iwaqtnxjda6ickh23j5gswykpnsoejmxtcsb63gp.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[16, 3, 3, 3][27, 9, 3, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg1_1, %arg0_1, None, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/yd/cydsr5yjich6rjudfbaqeyhmf2aeucrfateg3w2ig5aweqf7c3wa.py
# Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_1 => add, add_1, mul, mul_1, rsqrt, sub, unsqueeze, unsqueeze_1, unsqueeze_2, unsqueeze_3, unsqueeze_4, unsqueeze_5, unsqueeze_6, unsqueeze_7
#   x_2 => add_2, div, exp, neg
# Graph fragment:
#   %convolution : Tensor "f32[1, 16, 128, 128][262144, 1, 2048, 16]cuda:0" = PlaceHolder[target=convolution]
#   %arg2_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg5_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %add_1 : Tensor "f32[1, 16, 128, 128][262144, 1, 2048, 16]cuda:0" = PlaceHolder[target=add_1]
#   %unsqueeze : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg2_1, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, -1), kwargs = {})
#   %sub : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution, %unsqueeze_1), kwargs = {})
#   %add : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg3_1, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt, -1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_2, -1), kwargs = {})
#   %mul : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %unsqueeze_3), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg4_1, -1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, -1), kwargs = {})
#   %mul_1 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %unsqueeze_5), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg5_1, -1), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_6, -1), kwargs = {})
#   %add_1 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %unsqueeze_7), kwargs = {})
#   %neg : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_1,), kwargs = {})
#   %exp : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg,), kwargs = {})
#   %add_2 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, %add_2), kwargs = {})
#   return %add_1,%div
triton_poi_fused__native_batch_norm_legit_no_training_silu_2 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fc/cfc76lcxnctyqaybeoor27fh5xisgybvnfpi6cv5wynqpvwwquqx.py
# Topologically Sorted Source Nodes: [x_4, x_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_4 => add_3, add_4, mul_2, mul_3, rsqrt_1, sub_1, unsqueeze_10, unsqueeze_11, unsqueeze_12, unsqueeze_13, unsqueeze_14, unsqueeze_15, unsqueeze_8, unsqueeze_9
#   x_5 => add_5, div_1, exp_1, neg_1
# Graph fragment:
#   %convolution_1 : Tensor "f32[1, 32, 128, 128][524288, 1, 4096, 32]cuda:0" = PlaceHolder[target=convolution_1]
#   %arg7_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %add_4 : Tensor "f32[1, 32, 128, 128][524288, 1, 4096, 32]cuda:0" = PlaceHolder[target=add_4]
#   %unsqueeze_8 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg7_1, -1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_8, -1), kwargs = {})
#   %sub_1 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_1, %unsqueeze_9), kwargs = {})
#   %add_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg8_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_3,), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_1, -1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, -1), kwargs = {})
#   %mul_2 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %unsqueeze_11), kwargs = {})
#   %unsqueeze_12 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg9_1, -1), kwargs = {})
#   %unsqueeze_13 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_12, -1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %unsqueeze_13), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg10_1, -1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_14, -1), kwargs = {})
#   %add_4 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %unsqueeze_15), kwargs = {})
#   %neg_1 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_4,), kwargs = {})
#   %exp_1 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_1,), kwargs = {})
#   %add_5 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_1, 1), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_4, %add_5), kwargs = {})
#   return %add_4,%div_1
triton_poi_fused__native_batch_norm_legit_no_training_silu_3 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /workspace/work/survey/cache/jv/cjvg2rkhhsoquww7754zx5hjveshcgkprd6akyt53nyhcne4tlfm.py
# Topologically Sorted Source Nodes: [x_10, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   x_10 => add_10, add_9, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
#   x_11 => add_11
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 16, 128, 128][262144, 1, 2048, 16]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg17_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[16][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %div : Tensor "f32[1, 16, 128, 128][262144, 1, 2048, 16]cuda:0" = PlaceHolder[target=div]
#   %unsqueeze_24 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %add_9 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[16][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_9,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[16, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg20_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[16, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_10 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   %add_11 : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %div), kwargs = {})
#   return %add_11
triton_poi_fused__native_batch_norm_legit_no_training_add_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4194560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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


# kernel path: /workspace/work/survey/cache/az/cazspxpbvcgu46fpbzgaxxieyb2kwqlscjqvaahsrbt3nmxg5fk4.py
# Topologically Sorted Source Nodes: [x_16, x_17], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_16 => add_15, add_16, mul_10, mul_11, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   x_17 => add_17, div_4, exp_4, neg_4
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 32, 64, 64][131072, 1, 2048, 32]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg27_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %add_16 : Tensor "f32[1, 32, 64, 64][131072, 1, 2048, 32]cuda:0" = PlaceHolder[target=add_16]
#   %unsqueeze_40 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg27_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_41), kwargs = {})
#   %add_15 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_16 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_47), kwargs = {})
#   %neg_4 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_16,), kwargs = {})
#   %exp_4 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_17 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[1, 32, 64, 64][131072, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_16, %add_17), kwargs = {})
#   return %add_16,%div_4
triton_poi_fused__native_batch_norm_legit_no_training_silu_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1573376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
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


# kernel path: /workspace/work/survey/cache/eh/cehlxsunlyx7smdz434lroy5v7xyapjqmnq2hqd76bwbeadncp3z.py
# Topologically Sorted Source Nodes: [x_19], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_19 => add_18, add_19, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg32_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %unsqueeze_48 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_49), kwargs = {})
#   %add_18 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg33_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_19 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   return %add_19
triton_poi_fused__native_batch_norm_legit_no_training_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1180032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 24)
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


# kernel path: /workspace/work/survey/cache/ja/cja2p6vffjsv6qdhcvsy56kuo4u54fkxzqtwqecj6ow3xbaya3tt.py
# Topologically Sorted Source Nodes: [x_21, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_21 => add_20, add_21, mul_14, mul_15, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   x_22 => add_22, div_5, exp_5, neg_5
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 48, 64, 64][196608, 1, 3072, 48]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg37_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %arg39_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg40_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %add_21 : Tensor "f32[1, 48, 64, 64][196608, 1, 3072, 48]cuda:0" = PlaceHolder[target=add_21]
#   %unsqueeze_56 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %add_20 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg38_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_21 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_63), kwargs = {})
#   %neg_5 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_21,), kwargs = {})
#   %exp_5 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_22 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[1, 48, 64, 64][196608, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_21, %add_22), kwargs = {})
#   return %add_21,%div_5
triton_poi_fused__native_batch_norm_legit_no_training_silu_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2360064}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/g2/cg2exf3ty54l572wms3nf2jm4crczfnytzbk664yts2esx6dzonh.py
# Topologically Sorted Source Nodes: [x_27, x_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   x_27 => add_26, add_27, mul_18, mul_19, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   x_28 => add_28
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg47_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %arg48_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %arg49_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %add_19 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0" = PlaceHolder[target=add_19]
#   %unsqueeze_72 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg47_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_73), kwargs = {})
#   %add_26 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg48_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[24][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_26,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[24, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg50_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[24, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_27 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %unsqueeze_79), kwargs = {})
#   %add_28 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_27, %add_19), kwargs = {})
#   return %add_28
triton_poi_fused__native_batch_norm_legit_no_training_add_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1573248}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 24)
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


# kernel path: /workspace/work/survey/cache/st/cstkmylzif423fjcmashx62piek7uc6lmq3yq7bxeyledhhmqunu.py
# Topologically Sorted Source Nodes: [x_42, x_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_42 => add_41, add_42, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, unsqueeze_118, unsqueeze_119
#   x_43 => add_43, div_10, exp_10, neg_10
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=convolution_14]
#   %arg72_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %arg73_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %arg74_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %arg75_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %add_42 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=add_42]
#   %unsqueeze_112 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, -1), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, -1), kwargs = {})
#   %sub_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_14, %unsqueeze_113), kwargs = {})
#   %add_41 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_41,), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_14, -1), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_114, -1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %unsqueeze_115), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg74_1, -1), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, -1), kwargs = {})
#   %mul_29 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %unsqueeze_117), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg75_1, -1), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, -1), kwargs = {})
#   %add_42 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_119), kwargs = {})
#   %neg_10 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_42,), kwargs = {})
#   %exp_10 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_43 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_10, 1), kwargs = {})
#   %div_10 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_42, %add_43), kwargs = {})
#   return %add_42,%div_10
triton_poi_fused__native_batch_norm_legit_no_training_silu_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 590592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jp/cjpvm3tkzquelv5nrmndvpik6iaidijyc2xt5osdgqmkf5pwvphx.py
# Topologically Sorted Source Nodes: [x_45], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_45 => add_44, add_45, mul_30, mul_31, rsqrt_15, sub_15, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg77_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %arg78_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %arg80_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %unsqueeze_120 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg77_1, -1), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_120, -1), kwargs = {})
#   %sub_15 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_15, %unsqueeze_121), kwargs = {})
#   %add_44 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg78_1, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[48][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_15, -1), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, -1), kwargs = {})
#   %mul_30 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %unsqueeze_123), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, -1), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, -1), kwargs = {})
#   %mul_31 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %unsqueeze_125), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[48, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg80_1, -1), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[48, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_126, -1), kwargs = {})
#   %add_45 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_31, %unsqueeze_127), kwargs = {})
#   return %add_45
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 590592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vz/cvz7fgef6xgoqpn5tj7tnub4tflvdfxe7w2dibw4hwi6w6ug5iy7.py
# Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_46 => convolution_16
# Graph fragment:
#   %arg81_1 : Tensor "f32[48, 48, 3, 3][432, 9, 3, 1]cuda:0" = PlaceHolder[target=arg81_1]
#   %convolution_16 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_45, %arg81_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf45
triton_poi_fused_convolution_11 = async_compile.triton('triton_poi_fused_convolution_11', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 165888, 'x': 82944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2304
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


# kernel path: /workspace/work/survey/cache/zy/czyfg6ytn33yeywfv5k523mcfo4sysmar54im4w4bvxtcszaqozr.py
# Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, layer_norm], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm => add_49, add_50, clone_1, mul_34, mul_35, rsqrt_17, sub_17, var_mean
#   reshape => view
#   reshape_1 => clone, view_1
#   transpose_1 => permute_1
#   x_50 => permute
#   x_51 => view_2
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_17]
#   %getitem_1 : Tensor "f32[4, 256, 1][1, 4, 1024]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf51 : Tensor "f32[4, 256, 1][1, 4, 1024]cuda:0" = PlaceHolder[target=buf51]
#   %arg87_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg87_1]
#   %arg88_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %view : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_17, [1024, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1024, 16, 2, 2][64, 2, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "f32[1024, 16, 2, 2][64, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 256, 4][65536, 1024, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 256, 4]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 4, 256, 64][65536, 1, 4, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 3, 2, 1]), kwargs = {})
#   %view_2 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_1, [4, 256, 64]), kwargs = {})
#   %clone_1 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_2,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_1, %getitem_1), kwargs = {})
#   %add_49 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_49,), kwargs = {})
#   %mul_34 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_17), kwargs = {})
#   %mul_35 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_34, %arg87_1), kwargs = {})
#   %add_50 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %arg88_1), kwargs = {})
#   return %getitem_1,%buf51,%add_50
triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_12 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 786944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_12(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    r0_2 = r0_index
    x0 = (xindex % 4)
    x1 = xindex // 4
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 64*((x0 % 2)) + 128*((x1 % 16)) + 2048*(x0 // 2) + 4096*(x1 // 16)), xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_2), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr2 + (r0_2), None, eviction_policy='evict_last')
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 64.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_2 + 64*x1 + 16384*x0), tmp26, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tn/ctnopq6tli4gubqrvocml5gm3srvyjmtnzmv7cnsqxfv7hcokcg6.py
# Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, x_54, x_56, layer_norm_1], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_1 => add_52, add_53, clone_2, mul_36, mul_37, rsqrt_18, sub_18, var_mean_1
#   reshape => view
#   reshape_1 => clone, view_1
#   transpose_1 => permute_1
#   x_50 => permute
#   x_51 => view_2
#   x_54 => add_tensor_26, view_8
#   x_56 => add_51
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg92_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg92_1]
#   %mm_default_26 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_26]
#   %getitem_10 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf62 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=buf62]
#   %arg93_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg93_1]
#   %arg94_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %view : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_17, [1024, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1024, 16, 2, 2][64, 2, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "f32[1024, 16, 2, 2][64, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 256, 4][65536, 1024, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 256, 4]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 4, 256, 64][65536, 1, 4, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 3, 2, 1]), kwargs = {})
#   %view_2 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_1, [4, 256, 64]), kwargs = {})
#   %add_tensor_26 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg92_1, %mm_default_26), kwargs = {})
#   %view_8 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_26, [4, 256, 64]), kwargs = {})
#   %add_51 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_2, %view_8), kwargs = {})
#   %clone_2 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_51,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_2, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_2, %getitem_10), kwargs = {})
#   %add_52 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %mul_36 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_37 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %arg93_1), kwargs = {})
#   %add_53 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %arg94_1), kwargs = {})
#   return %getitem_10,%buf62,%add_53
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_13 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1049344}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    r0_2 = r0_index
    x0 = (xindex % 256)
    x1 = xindex // 256
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 64*((x1 % 2)) + 128*((x0 % 16)) + 2048*(x1 // 2) + 4096*(x0 // 16)), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (r0_2 + 64*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_2), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 64*x3), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w5/cw5b3ay3wsvljpnosabo6fkfjgh4ox35v77ptsjbqghqwtlmqinp.py
# Topologically Sorted Source Nodes: [x_57, x_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
# Source node to ATen node mapping:
#   x_57 => add_tensor_25, view_10
#   x_58 => add_54, div_12, exp_12, neg_12
# Graph fragment:
#   %arg96_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %mm_default_25 : Tensor "f32[1024, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_25]
#   %add_tensor_25 : Tensor "f32[1024, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg96_1, %mm_default_25), kwargs = {})
#   %view_10 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_25, [4, 256, 128]), kwargs = {})
#   %neg_12 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_10,), kwargs = {})
#   %exp_12 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_12,), kwargs = {})
#   %add_54 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_12, 1), kwargs = {})
#   %div_12 : Tensor "f32[4, 256, 128][32768, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_10, %add_54), kwargs = {})
#   return %div_12
triton_poi_fused__unsafe_view_addmm_silu_14 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_silu_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_silu_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1573376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_silu_14(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4r/c4r7uw4xxqk5mfzarqurohchs32mlvdshbyctchebaplg47jkqhp.py
# Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, x_54, x_56, x_60, x_62, layer_norm_2], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_2 => add_56, add_57, clone_3, mul_38, mul_39, rsqrt_19, sub_19, var_mean_2
#   reshape => view
#   reshape_1 => clone, view_1
#   transpose_1 => permute_1
#   x_50 => permute
#   x_51 => view_2
#   x_54 => add_tensor_26, view_8
#   x_56 => add_51
#   x_60 => add_tensor_24, view_12
#   x_62 => add_55
# Graph fragment:
#   %convolution_17 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_17]
#   %arg92_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg92_1]
#   %mm_default_26 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_26]
#   %arg98_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %mm_default_24 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_24]
#   %add_55 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0" = PlaceHolder[target=add_55]
#   %getitem_12 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf70 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=buf70]
#   %arg99_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg99_1]
#   %arg100_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg100_1]
#   %view : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_17, [1024, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1024, 16, 2, 2][64, 2, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1, 3]), kwargs = {})
#   %clone : Tensor "f32[1024, 16, 2, 2][64, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 256, 4][65536, 1024, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 256, 4]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 4, 256, 64][65536, 1, 4, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 3, 2, 1]), kwargs = {})
#   %view_2 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_1, [4, 256, 64]), kwargs = {})
#   %add_tensor_26 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg92_1, %mm_default_26), kwargs = {})
#   %view_8 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_26, [4, 256, 64]), kwargs = {})
#   %add_51 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_2, %view_8), kwargs = {})
#   %add_tensor_24 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg98_1, %mm_default_24), kwargs = {})
#   %view_12 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [4, 256, 64]), kwargs = {})
#   %add_55 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_51, %view_12), kwargs = {})
#   %clone_3 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_55,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_3, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_3, %getitem_12), kwargs = {})
#   %add_56 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-05), kwargs = {})
#   %rsqrt_19 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
#   %mul_38 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
#   %mul_39 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %arg99_1), kwargs = {})
#   %add_57 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %arg100_1), kwargs = {})
#   return %add_55,%getitem_12,%buf70,%add_57
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_15 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1836032}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    r0_2 = r0_index
    x0 = (xindex % 256)
    x1 = xindex // 256
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 64*((x1 % 2)) + 128*((x0 % 16)) + 2048*(x1 // 2) + 4096*(x0 // 16)), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (r0_2 + 64*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_2 + 64*x3), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_2), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_2), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 64.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_2 + 64*x3), tmp8, xmask)
    tl.store(out_ptr2 + (r0_2 + 64*x3), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/aq/caqg32y54pz2mlhzgazuwreflcyqutg43v4fes6yz3zw7kcyb55j.py
# Topologically Sorted Source Nodes: [x_65, x_67, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_3 => add_59, add_60, clone_4, mul_40, mul_41, rsqrt_20, sub_20, var_mean_3
#   x_65 => add_tensor_23, view_18
#   x_67 => add_58
# Graph fragment:
#   %add_55 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0" = PlaceHolder[target=add_55]
#   %arg104_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %mm_default_23 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %getitem_21 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf81 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=buf81]
#   %arg105_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %add_tensor_23 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, %mm_default_23), kwargs = {})
#   %view_18 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [4, 256, 64]), kwargs = {})
#   %add_58 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %view_18), kwargs = {})
#   %clone_4 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_58,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_4, %getitem_21), kwargs = {})
#   %add_59 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_59,), kwargs = {})
#   %mul_40 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_20), kwargs = {})
#   %mul_41 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %arg105_1), kwargs = {})
#   %add_60 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %arg106_1), kwargs = {})
#   return %getitem_21,%buf81,%add_60
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_16 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1049344}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 64.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 64*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6w/c6wuhnjnovenpvbsf5bamyh73l5mti3byddl7zx7wh4b2nfipj4q.py
# Topologically Sorted Source Nodes: [x_65, x_67, x_71, x_73, x_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_65 => add_tensor_23, view_18
#   x_67 => add_58
#   x_71 => add_tensor_21, view_22
#   x_73 => add_62
#   x_74 => clone_5, var_mean_4
# Graph fragment:
#   %add_55 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0" = PlaceHolder[target=add_55]
#   %arg104_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %mm_default_23 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %arg110_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %mm_default_21 : Tensor "f32[1024, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_21]
#   %clone_5 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0" = PlaceHolder[target=clone_5]
#   %add_tensor_23 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, %mm_default_23), kwargs = {})
#   %view_18 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [4, 256, 64]), kwargs = {})
#   %add_58 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %view_18), kwargs = {})
#   %add_tensor_21 : Tensor "f32[1024, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg110_1, %mm_default_21), kwargs = {})
#   %view_22 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [4, 256, 64]), kwargs = {})
#   %add_62 : Tensor "f32[4, 256, 64][1, 4, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_58, %view_22), kwargs = {})
#   %clone_5 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_62,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_5, [2]), kwargs = {correction: 0, keepdim: True})
#   return %clone_5,%getitem_23,%buf89
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_17 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 16384, 'r0_': 1311232}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp8, xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ks/cksziva5yryei24q25sny3odpvwp4l5kksidx7p7xx3wju7m25a4.py
# Topologically Sorted Source Nodes: [x_74, x_75, transpose_4, x_76, transpose_5, x_77], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
# Source node to ATen node mapping:
#   transpose_4 => permute_14
#   transpose_5 => permute_15
#   x_74 => add_63, add_64, mul_42, mul_43, rsqrt_21, sub_21, var_mean_4
#   x_75 => view_23
#   x_76 => clone_6, view_24
#   x_77 => clone_7
# Graph fragment:
#   %clone_5 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0" = PlaceHolder[target=clone_5]
#   %getitem_23 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf89 : Tensor "f32[4, 256, 1][256, 1, 1024]cuda:0" = PlaceHolder[target=buf89]
#   %arg111_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg111_1]
#   %arg112_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_5, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_21 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_5, %getitem_23), kwargs = {})
#   %add_63 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_63,), kwargs = {})
#   %mul_42 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %rsqrt_21), kwargs = {})
#   %mul_43 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg111_1), kwargs = {})
#   %add_64 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg112_1), kwargs = {})
#   %view_23 : Tensor "f32[1, 4, 256, 64][65536, 16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_64, [1, 4, 256, -1]), kwargs = {})
#   %permute_14 : Tensor "f32[1, 64, 256, 4][65536, 1, 64, 16384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 3, 2, 1]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 64, 256, 4][65536, 1024, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_14,), kwargs = {memory_format: torch.contiguous_format})
#   %view_24 : Tensor "f32[1024, 16, 2, 2][64, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_6, [1024, 16, 2, 2]), kwargs = {})
#   %permute_15 : Tensor "f32[1024, 2, 16, 2][64, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 2, 1, 3]), kwargs = {})
#   %clone_7 : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_15,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_7
triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_18 = async_compile.triton('triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 16384}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 262144, 'x': 8704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4
    xnumel = 16384
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = tl.full([XBLOCK], True, tl.int1)[None, :]
    x2 = (xindex % 16)
    x3 = xindex // 16
    y4 = yindex
    x5 = xindex
    y0 = (yindex % 2)
    y1 = yindex // 2
    tmp0 = tl.load(in_ptr0 + (64*(((x2 + 16*x3) % 256)) + 16384*y4 + (x3 // 16)), ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (256*y4 + ((x5 % 256))), ymask)
    tmp3 = tl.load(in_ptr2 + (256*y4 + ((x5 % 256))), ymask)
    tmp10 = tl.load(in_ptr3 + (x3 // 16), None, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x3 // 16), None, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 64.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (y0 + 2*x2 + 32*y1 + 64*x3), tmp13, ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ch/cch2zdd5yhuvckrbswpkituhgovx4gg5xayankh3kqemahdes6xm.py
# Topologically Sorted Source Nodes: [x_74, x_75, transpose_4, x_76, transpose_5, x_77, x_78], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   transpose_4 => permute_14
#   transpose_5 => permute_15
#   x_74 => add_63, add_64, mul_42, mul_43, rsqrt_21, sub_21, var_mean_4
#   x_75 => view_23
#   x_76 => clone_6, view_24
#   x_77 => clone_7, view_25
#   x_78 => convolution_18
# Graph fragment:
#   %clone_7 : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0" = PlaceHolder[target=clone_7]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_5, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_21 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_5, %getitem_23), kwargs = {})
#   %add_63 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[4, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_63,), kwargs = {})
#   %mul_42 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %rsqrt_21), kwargs = {})
#   %mul_43 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg111_1), kwargs = {})
#   %add_64 : Tensor "f32[4, 256, 64][16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg112_1), kwargs = {})
#   %view_23 : Tensor "f32[1, 4, 256, 64][65536, 16384, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_64, [1, 4, 256, -1]), kwargs = {})
#   %permute_14 : Tensor "f32[1, 64, 256, 4][65536, 1, 64, 16384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 3, 2, 1]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 64, 256, 4][65536, 1024, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_14,), kwargs = {memory_format: torch.contiguous_format})
#   %view_24 : Tensor "f32[1024, 16, 2, 2][64, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_6, [1024, 16, 2, 2]), kwargs = {})
#   %permute_15 : Tensor "f32[1024, 2, 16, 2][64, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 2, 1, 3]), kwargs = {})
#   %clone_7 : Tensor "f32[1024, 2, 16, 2][64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_15,), kwargs = {memory_format: torch.contiguous_format})
#   %view_25 : Tensor "f32[1, 64, 32, 32][65536, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_7, [1, 64, 32, 32]), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_25, %arg113_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf92
triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_19 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 1024}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_19(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 1024
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 1024*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 64*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ni/cnipsuc6kgs677lmdzmxkqix7lx2h3wzrdqfaji6x5r3pcqhz6xq.py
# Topologically Sorted Source Nodes: [x_80, cat], Original ATen: [aten.silu, aten.cat]
# Source node to ATen node mapping:
#   cat => cat
#   x_80 => add_67, div_14, exp_14, neg_14
# Graph fragment:
#   %add_45 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=add_45]
#   %add_66 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=add_66]
#   %neg_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_66,), kwargs = {})
#   %exp_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_14,), kwargs = {})
#   %add_67 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_14, 1), kwargs = {})
#   %div_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_66, %add_67), kwargs = {})
#   %cat : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_45, %div_14], 1), kwargs = {})
#   return %cat
triton_poi_fused_cat_silu_20 = async_compile.triton('triton_poi_fused_cat_silu_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_silu_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1179648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_silu_20(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 96)
    x1 = xindex // 96
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 48, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (48*x1 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 96, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (48*x1 + ((-48) + x0)), tmp8, eviction_policy='evict_last', other=0.0)
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp8, tmp16, tmp17)
    tmp19 = tl.where(tmp6, tmp7, tmp18)
    tl.store(out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ct/cctmalbl2vhkecguhqnwmwyfg7psxyqaqkb54osksjp3nj3vakjy.py
# Topologically Sorted Source Nodes: [x_80, cat, x_81], Original ATen: [aten.silu, aten.cat, aten.convolution]
# Source node to ATen node mapping:
#   cat => cat
#   x_80 => add_67, div_14, exp_14, neg_14
#   x_81 => convolution_19
# Graph fragment:
#   %arg118_1 : Tensor "f32[48, 96, 3, 3][864, 9, 3, 1]cuda:0" = PlaceHolder[target=arg118_1]
#   %neg_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_66,), kwargs = {})
#   %exp_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_14,), kwargs = {})
#   %add_67 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_14, 1), kwargs = {})
#   %div_14 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_66, %add_67), kwargs = {})
#   %cat : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_45, %div_14], 1), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 48, 32, 32][49152, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat, %arg118_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf96
triton_poi_fused_cat_convolution_silu_21 = async_compile.triton('triton_poi_fused_cat_convolution_silu_21', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_cat_convolution_silu_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 331776, 'x': 165888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_silu_21(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    y0 = (yindex % 96)
    y1 = yindex // 96
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 96*x2 + 864*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yc/cyczinwhifq5sxrbnumjilym2h6eafwo5y6hv4z2wcdklai7sq7f.py
# Topologically Sorted Source Nodes: [x_85, x_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_85 => add_71, add_72, mul_48, mul_49, rsqrt_24, sub_24, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157, unsqueeze_158, unsqueeze_159
#   x_86 => add_73, div_16, exp_16, neg_16
# Graph fragment:
#   %convolution_20 : Tensor "f32[1, 96, 32, 32][98304, 1, 3072, 96]cuda:0" = PlaceHolder[target=convolution_20]
#   %arg124_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %arg125_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %arg126_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %arg127_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %add_72 : Tensor "f32[1, 96, 32, 32][98304, 1, 3072, 96]cuda:0" = PlaceHolder[target=add_72]
#   %unsqueeze_152 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %sub_24 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_20, %unsqueeze_153), kwargs = {})
#   %add_71 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg125_1, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_71,), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_24, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_48 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg126_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %mul_49 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %unsqueeze_157), kwargs = {})
#   %unsqueeze_158 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg127_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %add_72 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %unsqueeze_159), kwargs = {})
#   %neg_16 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_72,), kwargs = {})
#   %exp_16 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_73 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[1, 96, 32, 32][98304, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_72, %add_73), kwargs = {})
#   return %add_72,%div_16
triton_poi_fused__native_batch_norm_legit_no_training_silu_22 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_22', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1181184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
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


# kernel path: /workspace/work/survey/cache/3x/c3x4z2g7ihq63tloguak7bo5nsqyhtjkq5cahgcchx66hnqeuxdo.py
# Topologically Sorted Source Nodes: [x_88, x_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_88 => add_74, add_75, mul_50, mul_51, rsqrt_25, sub_25, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165, unsqueeze_166, unsqueeze_167
#   x_89 => add_76, div_17, exp_17, neg_17
# Graph fragment:
#   %convolution_21 : Tensor "f32[1, 96, 16, 16][24576, 1, 1536, 96]cuda:0" = PlaceHolder[target=convolution_21]
#   %arg129_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg129_1]
#   %arg130_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg130_1]
#   %arg131_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %arg132_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg132_1]
#   %add_75 : Tensor "f32[1, 96, 16, 16][24576, 1, 1536, 96]cuda:0" = PlaceHolder[target=add_75]
#   %unsqueeze_160 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg129_1, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_21, %unsqueeze_161), kwargs = {})
#   %add_74 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg130_1, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[96][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_74,), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_25, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_165), kwargs = {})
#   %unsqueeze_166 : Tensor "f32[96, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg132_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %add_75 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_167), kwargs = {})
#   %neg_17 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_75,), kwargs = {})
#   %exp_17 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_17,), kwargs = {})
#   %add_76 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_17, 1), kwargs = {})
#   %div_17 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_75, %add_76), kwargs = {})
#   return %add_75,%div_17
triton_poi_fused__native_batch_norm_legit_no_training_silu_23 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 296448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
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


# kernel path: /workspace/work/survey/cache/4o/c4ols4f2hhnymqpvz6f4dqeryo5jhqtiaozoqxa6rzdv322xjafi.py
# Topologically Sorted Source Nodes: [x_91], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_91 => add_77, add_78, mul_52, mul_53, rsqrt_26, sub_26, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173, unsqueeze_174, unsqueeze_175
# Graph fragment:
#   %convolution_22 : Tensor "f32[1, 64, 16, 16][16384, 1, 1024, 64]cuda:0" = PlaceHolder[target=convolution_22]
#   %arg134_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg134_1]
#   %arg135_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg135_1]
#   %arg136_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg136_1]
#   %arg137_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg137_1]
#   %unsqueeze_168 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg134_1, -1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, -1), kwargs = {})
#   %sub_26 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_22, %unsqueeze_169), kwargs = {})
#   %add_77 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg135_1, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_77,), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_26, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_52 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg136_1, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %mul_53 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %unsqueeze_173), kwargs = {})
#   %unsqueeze_174 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg137_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %add_78 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_175), kwargs = {})
#   return %add_78
triton_poi_fused__native_batch_norm_legit_no_training_24 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 197632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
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


# kernel path: /workspace/work/survey/cache/js/cjsig7w2zx5ws6hrghbv5ql6frb4vlsarhceue3v24sj3lklye5b.py
# Topologically Sorted Source Nodes: [x_92], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_92 => convolution_23
# Graph fragment:
#   %arg138_1 : Tensor "f32[64, 64, 3, 3][576, 9, 3, 1]cuda:0" = PlaceHolder[target=arg138_1]
#   %convolution_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_78, %arg138_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf108
triton_poi_fused_convolution_25 = async_compile.triton('triton_poi_fused_convolution_25', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 294912, 'x': 147456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_25(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4096
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 64)
    y1 = yindex // 64
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 64*x2 + 576*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tp/ctpqlimfydphyrqf5o5tpupfr54lpjtip2gz453cu6gql5kowxav.py
# Topologically Sorted Source Nodes: [x_93, x_94], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_93 => add_79, add_80, mul_54, mul_55, rsqrt_27, sub_27, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181, unsqueeze_182, unsqueeze_183
#   x_94 => add_81, div_18, exp_18, neg_18
# Graph fragment:
#   %convolution_23 : Tensor "f32[1, 64, 16, 16][16384, 1, 1024, 64]cuda:0" = PlaceHolder[target=convolution_23]
#   %arg139_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg139_1]
#   %arg140_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg140_1]
#   %arg141_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %arg142_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg142_1]
#   %add_80 : Tensor "f32[1, 64, 16, 16][16384, 1, 1024, 64]cuda:0" = PlaceHolder[target=add_80]
#   %unsqueeze_176 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg139_1, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %sub_27 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_23, %unsqueeze_177), kwargs = {})
#   %add_79 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg140_1, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_79,), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_27, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_54 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg141_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %mul_55 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_54, %unsqueeze_181), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg142_1, -1), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, -1), kwargs = {})
#   %add_80 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_55, %unsqueeze_183), kwargs = {})
#   %neg_18 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_80,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_81 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_80, %add_81), kwargs = {})
#   return %add_80,%div_18
triton_poi_fused__native_batch_norm_legit_no_training_silu_26 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_26', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 197632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nc/cnc7sajcba6l37dpyndgbvqjddbvdcdc77uy54ftllrxmkoiwwwg.py
# Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, layer_norm_5], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_5 => add_82, add_83, clone_9, mul_56, mul_57, rsqrt_28, sub_28, var_mean_5
#   reshape_10 => clone_8, view_27
#   reshape_9 => view_26
#   transpose_7 => permute_17
#   x_96 => permute_16
#   x_97 => view_28
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 80, 16, 16][20480, 1, 1280, 80]cuda:0" = PlaceHolder[target=convolution_24]
#   %getitem_25 : Tensor "f32[4, 64, 1][1, 4, 256]cuda:0" = PlaceHolder[target=getitem_25]
#   %buf114 : Tensor "f32[4, 64, 1][1, 4, 256]cuda:0" = PlaceHolder[target=buf114]
#   %arg144_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg144_1]
#   %arg145_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg145_1]
#   %view_26 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_24, [640, 2, 8, 2]), kwargs = {})
#   %permute_16 : Tensor "f32[640, 8, 2, 2][32, 2, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_26, [0, 2, 1, 3]), kwargs = {})
#   %clone_8 : Tensor "f32[640, 8, 2, 2][32, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_16,), kwargs = {memory_format: torch.contiguous_format})
#   %view_27 : Tensor "f32[1, 80, 64, 4][20480, 256, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_8, [1, 80, 64, 4]), kwargs = {})
#   %permute_17 : Tensor "f32[1, 4, 64, 80][20480, 1, 4, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [0, 3, 2, 1]), kwargs = {})
#   %view_28 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [4, 64, 80]), kwargs = {})
#   %clone_9 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_28,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_9, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_28 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_9, %getitem_25), kwargs = {})
#   %add_82 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %mul_56 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %rsqrt_28), kwargs = {})
#   %mul_57 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_56, %arg144_1), kwargs = {})
#   %add_83 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %arg145_1), kwargs = {})
#   return %getitem_25,%buf114,%add_83
triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_27 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 246400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_27(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    r0_2 = r0_index
    x0 = (xindex % 4)
    x1 = xindex // 4
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 80*((x0 % 2)) + 160*((x1 % 8)) + 1280*(x0 // 2) + 2560*(x1 // 8)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 80.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_2 + 80*x1 + 5120*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iw/ciwi4ebcqjf7nwpbowyqnhrgwx6quylqsdysyxvws3jsathacmhs.py
# Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, x_100, x_102, layer_norm_6], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_6 => add_85, add_86, clone_10, mul_58, mul_59, rsqrt_29, sub_29, var_mean_6
#   reshape_10 => clone_8, view_27
#   reshape_9 => view_26
#   transpose_7 => permute_17
#   x_100 => add_tensor_20, view_34
#   x_102 => add_84
#   x_96 => permute_16
#   x_97 => view_28
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 80, 16, 16][20480, 1, 1280, 80]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg149_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %mm_default_20 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_20]
#   %getitem_34 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=getitem_34]
#   %buf125 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=buf125]
#   %arg150_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %arg151_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %view_26 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_24, [640, 2, 8, 2]), kwargs = {})
#   %permute_16 : Tensor "f32[640, 8, 2, 2][32, 2, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_26, [0, 2, 1, 3]), kwargs = {})
#   %clone_8 : Tensor "f32[640, 8, 2, 2][32, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_16,), kwargs = {memory_format: torch.contiguous_format})
#   %view_27 : Tensor "f32[1, 80, 64, 4][20480, 256, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_8, [1, 80, 64, 4]), kwargs = {})
#   %permute_17 : Tensor "f32[1, 4, 64, 80][20480, 1, 4, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [0, 3, 2, 1]), kwargs = {})
#   %view_28 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [4, 64, 80]), kwargs = {})
#   %add_tensor_20 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg149_1, %mm_default_20), kwargs = {})
#   %view_34 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_20, [4, 64, 80]), kwargs = {})
#   %add_84 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_28, %view_34), kwargs = {})
#   %clone_10 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_84,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_10, %getitem_34), kwargs = {})
#   %add_85 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_33, 1e-05), kwargs = {})
#   %rsqrt_29 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_85,), kwargs = {})
#   %mul_58 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_29), kwargs = {})
#   %mul_59 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %arg150_1), kwargs = {})
#   %add_86 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %arg151_1), kwargs = {})
#   return %getitem_34,%buf125,%add_86
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_28 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 328640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    r0_2 = r0_index
    x0 = (xindex % 64)
    x1 = xindex // 64
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 80*((x1 % 2)) + 160*((x0 % 8)) + 1280*(x1 // 2) + 2560*(x0 // 8)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 80*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 80.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 80*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ti/ctituealbesqwexoqohziht7lqa74owrx4m3o5gnmkp7ntlapqkb.py
# Topologically Sorted Source Nodes: [x_103, x_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
# Source node to ATen node mapping:
#   x_103 => add_tensor_19, view_36
#   x_104 => add_87, div_19, exp_19, neg_19
# Graph fragment:
#   %arg153_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg153_1]
#   %mm_default_19 : Tensor "f32[256, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_19]
#   %add_tensor_19 : Tensor "f32[256, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg153_1, %mm_default_19), kwargs = {})
#   %view_36 : Tensor "f32[4, 64, 160][10240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_19, [4, 64, 160]), kwargs = {})
#   %neg_19 : Tensor "f32[4, 64, 160][10240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_36,), kwargs = {})
#   %exp_19 : Tensor "f32[4, 64, 160][10240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_87 : Tensor "f32[4, 64, 160][10240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_19, 1), kwargs = {})
#   %div_19 : Tensor "f32[4, 64, 160][10240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_36, %add_87), kwargs = {})
#   return %div_19
triton_poi_fused__unsafe_view_addmm_silu_29 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_silu_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_silu_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 492160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_silu_29(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 40960
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 160)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vp/cvp7qampztkxy2reqbypihri4olaqvx3rpizxcyakp3vutlgyaje.py
# Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, x_100, x_102, x_106, x_108, layer_norm_7], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_7 => add_89, add_90, clone_11, mul_60, mul_61, rsqrt_30, sub_30, var_mean_7
#   reshape_10 => clone_8, view_27
#   reshape_9 => view_26
#   transpose_7 => permute_17
#   x_100 => add_tensor_20, view_34
#   x_102 => add_84
#   x_106 => add_tensor_18, view_38
#   x_108 => add_88
#   x_96 => permute_16
#   x_97 => view_28
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 80, 16, 16][20480, 1, 1280, 80]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg149_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %mm_default_20 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_20]
#   %arg155_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %mm_default_18 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_18]
#   %add_88 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=add_88]
#   %getitem_36 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=getitem_36]
#   %buf133 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=buf133]
#   %arg156_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %arg157_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %view_26 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_24, [640, 2, 8, 2]), kwargs = {})
#   %permute_16 : Tensor "f32[640, 8, 2, 2][32, 2, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_26, [0, 2, 1, 3]), kwargs = {})
#   %clone_8 : Tensor "f32[640, 8, 2, 2][32, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_16,), kwargs = {memory_format: torch.contiguous_format})
#   %view_27 : Tensor "f32[1, 80, 64, 4][20480, 256, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_8, [1, 80, 64, 4]), kwargs = {})
#   %permute_17 : Tensor "f32[1, 4, 64, 80][20480, 1, 4, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [0, 3, 2, 1]), kwargs = {})
#   %view_28 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_17, [4, 64, 80]), kwargs = {})
#   %add_tensor_20 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg149_1, %mm_default_20), kwargs = {})
#   %view_34 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_20, [4, 64, 80]), kwargs = {})
#   %add_84 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_28, %view_34), kwargs = {})
#   %add_tensor_18 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg155_1, %mm_default_18), kwargs = {})
#   %view_38 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_18, [4, 64, 80]), kwargs = {})
#   %add_88 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_84, %view_38), kwargs = {})
#   %clone_11 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_88,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_11, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_30 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_11, %getitem_36), kwargs = {})
#   %add_89 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_35, 1e-05), kwargs = {})
#   %rsqrt_30 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_89,), kwargs = {})
#   %mul_60 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_30, %rsqrt_30), kwargs = {})
#   %mul_61 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %arg156_1), kwargs = {})
#   %add_90 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_61, %arg157_1), kwargs = {})
#   return %add_88,%getitem_36,%buf133,%add_90
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_30 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 574720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    r0_2 = r0_index
    x0 = (xindex % 64)
    x1 = xindex // 64
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 80*((x1 % 2)) + 160*((x0 % 8)) + 1280*(x1 // 2) + 2560*(x0 // 8)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_2 + 80*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_2 + 80*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 80.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_2 + 80*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_2 + 80*x3), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/72/c72fcvi2jwxtz4vqgnoqwlcldslzeosvux46d4z42q47cugbvw4z.py
# Topologically Sorted Source Nodes: [x_111, x_113, layer_norm_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_8 => add_92, add_93, clone_12, mul_62, mul_63, rsqrt_31, sub_31, var_mean_8
#   x_111 => add_tensor_17, view_44
#   x_113 => add_91
# Graph fragment:
#   %add_88 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=add_88]
#   %arg161_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %mm_default_17 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_17]
#   %getitem_45 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=getitem_45]
#   %buf144 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=buf144]
#   %arg162_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg162_1]
#   %arg163_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg163_1]
#   %add_tensor_17 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg161_1, %mm_default_17), kwargs = {})
#   %view_44 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_17, [4, 64, 80]), kwargs = {})
#   %add_91 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_88, %view_44), kwargs = {})
#   %clone_12 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_91,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_12, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_31 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_12, %getitem_45), kwargs = {})
#   %add_92 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_44, 1e-05), kwargs = {})
#   %rsqrt_31 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_92,), kwargs = {})
#   %mul_62 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %rsqrt_31), kwargs = {})
#   %mul_63 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_62, %arg162_1), kwargs = {})
#   %add_93 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %arg163_1), kwargs = {})
#   return %getitem_45,%buf144,%add_93
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 328640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 80.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 80*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lh/clhmydidap7zvyno2524awa42rfo6oyus6lcnukb3pp57ogsd7ma.py
# Topologically Sorted Source Nodes: [x_111, x_113, x_117, x_119, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_9 => add_96, add_97, clone_13, mul_64, mul_65, rsqrt_32, sub_32, var_mean_9
#   x_111 => add_tensor_17, view_44
#   x_113 => add_91
#   x_117 => add_tensor_15, view_48
#   x_119 => add_95
# Graph fragment:
#   %add_88 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=add_88]
#   %arg161_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %mm_default_17 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_17]
#   %arg167_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg167_1]
#   %mm_default_15 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %add_95 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=add_95]
#   %getitem_47 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=getitem_47]
#   %buf152 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=buf152]
#   %arg168_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg168_1]
#   %arg169_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %add_tensor_17 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg161_1, %mm_default_17), kwargs = {})
#   %view_44 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_17, [4, 64, 80]), kwargs = {})
#   %add_91 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_88, %view_44), kwargs = {})
#   %add_tensor_15 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg167_1, %mm_default_15), kwargs = {})
#   %view_48 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [4, 64, 80]), kwargs = {})
#   %add_95 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_91, %view_48), kwargs = {})
#   %clone_13 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_95,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_13, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_32 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_13, %getitem_47), kwargs = {})
#   %add_96 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_32 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %mul_64 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_32, %rsqrt_32), kwargs = {})
#   %mul_65 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg168_1), kwargs = {})
#   %add_97 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg169_1), kwargs = {})
#   return %add_95,%getitem_47,%buf152,%add_97
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 574720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 80.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 80*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 80*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e3/ce3whuuztyowzhetqslwkpvvdux2hwpfd55js2axvq7jnfwaluyl.py
# Topologically Sorted Source Nodes: [x_133, x_135, x_139, x_141, x_142], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_133 => add_tensor_11, view_64
#   x_135 => add_105
#   x_139 => add_tensor_9, view_68
#   x_141 => add_109
#   x_142 => clone_17, var_mean_13
# Graph fragment:
#   %add_102 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=add_102]
#   %arg185_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %mm_default_11 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_11]
#   %arg191_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg191_1]
#   %mm_default_9 : Tensor "f32[256, 80][80, 1]cuda:0" = PlaceHolder[target=mm_default_9]
#   %clone_17 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=clone_17]
#   %add_tensor_11 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg185_1, %mm_default_11), kwargs = {})
#   %view_64 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_11, [4, 64, 80]), kwargs = {})
#   %add_105 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_102, %view_64), kwargs = {})
#   %add_tensor_9 : Tensor "f32[256, 80][80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg191_1, %mm_default_9), kwargs = {})
#   %view_68 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_9, [4, 64, 80]), kwargs = {})
#   %add_109 : Tensor "f32[4, 64, 80][1, 4, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_105, %view_68), kwargs = {})
#   %clone_17 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_109,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_17, [2]), kwargs = {correction: 0, keepdim: True})
#   return %clone_17,%getitem_69,%buf190
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_33 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 4096, 'r0_': 410240}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 80*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 80, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_1 + 80*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ay/cay7r66kwflsgpnivpyxeqn6rbx2yl5cgrugcrbaed34kyiljgdv.py
# Topologically Sorted Source Nodes: [x_142, x_143, transpose_12, x_144, transpose_13, x_145], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
# Source node to ATen node mapping:
#   transpose_12 => permute_42
#   transpose_13 => permute_43
#   x_142 => add_110, add_111, mul_72, mul_73, rsqrt_36, sub_36, var_mean_13
#   x_143 => view_69
#   x_144 => clone_18, view_70
#   x_145 => clone_19
# Graph fragment:
#   %clone_17 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0" = PlaceHolder[target=clone_17]
#   %getitem_69 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=getitem_69]
#   %buf190 : Tensor "f32[4, 64, 1][64, 1, 256]cuda:0" = PlaceHolder[target=buf190]
#   %arg192_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg192_1]
#   %arg193_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg193_1]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_17, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_36 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_17, %getitem_69), kwargs = {})
#   %add_110 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_68, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_110,), kwargs = {})
#   %mul_72 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %rsqrt_36), kwargs = {})
#   %mul_73 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %arg192_1), kwargs = {})
#   %add_111 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %arg193_1), kwargs = {})
#   %view_69 : Tensor "f32[1, 4, 64, 80][20480, 5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_111, [1, 4, 64, -1]), kwargs = {})
#   %permute_42 : Tensor "f32[1, 80, 64, 4][20480, 1, 80, 5120]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_69, [0, 3, 2, 1]), kwargs = {})
#   %clone_18 : Tensor "f32[1, 80, 64, 4][20480, 256, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_42,), kwargs = {memory_format: torch.contiguous_format})
#   %view_70 : Tensor "f32[640, 8, 2, 2][32, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_18, [640, 8, 2, 2]), kwargs = {})
#   %permute_43 : Tensor "f32[640, 2, 8, 2][32, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_70, [0, 2, 1, 3]), kwargs = {})
#   %clone_19 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_43,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_19
triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_34 = async_compile.triton('triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 8192}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 81920, 'x': 2688}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_34(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4
    xnumel = 5120
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = (xindex % 8)
    x3 = xindex // 8
    y4 = yindex
    x5 = xindex
    y0 = (yindex % 2)
    y1 = yindex // 2
    tmp0 = tl.load(in_ptr0 + (80*(((x2 + 8*x3) % 64)) + 5120*y4 + (x3 // 8)), xmask & ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (64*y4 + ((x5 % 64))), xmask & ymask)
    tmp3 = tl.load(in_ptr2 + (64*y4 + ((x5 % 64))), xmask & ymask)
    tmp10 = tl.load(in_ptr3 + (x3 // 8), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x3 // 8), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 80.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (y0 + 2*x2 + 16*y1 + 32*x3), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rx/crx2mz3tdkvyga2tzzlz6pfnfifr5r2pmxqccd3vjxq2ugqzzoxv.py
# Topologically Sorted Source Nodes: [x_142, x_143, transpose_12, x_144, transpose_13, x_145, x_146], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   transpose_12 => permute_42
#   transpose_13 => permute_43
#   x_142 => add_110, add_111, mul_72, mul_73, rsqrt_36, sub_36, var_mean_13
#   x_143 => view_69
#   x_144 => clone_18, view_70
#   x_145 => clone_19, view_71
#   x_146 => convolution_25
# Graph fragment:
#   %clone_19 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0" = PlaceHolder[target=clone_19]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_17, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_36 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_17, %getitem_69), kwargs = {})
#   %add_110 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_68, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[4, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_110,), kwargs = {})
#   %mul_72 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_36, %rsqrt_36), kwargs = {})
#   %mul_73 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %arg192_1), kwargs = {})
#   %add_111 : Tensor "f32[4, 64, 80][5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_73, %arg193_1), kwargs = {})
#   %view_69 : Tensor "f32[1, 4, 64, 80][20480, 5120, 80, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_111, [1, 4, 64, -1]), kwargs = {})
#   %permute_42 : Tensor "f32[1, 80, 64, 4][20480, 1, 80, 5120]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_69, [0, 3, 2, 1]), kwargs = {})
#   %clone_18 : Tensor "f32[1, 80, 64, 4][20480, 256, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_42,), kwargs = {memory_format: torch.contiguous_format})
#   %view_70 : Tensor "f32[640, 8, 2, 2][32, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_18, [640, 8, 2, 2]), kwargs = {})
#   %permute_43 : Tensor "f32[640, 2, 8, 2][32, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_70, [0, 2, 1, 3]), kwargs = {})
#   %clone_19 : Tensor "f32[640, 2, 8, 2][32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_43,), kwargs = {memory_format: torch.contiguous_format})
#   %view_71 : Tensor "f32[1, 80, 16, 16][20480, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_19, [1, 80, 16, 16]), kwargs = {})
#   %convolution_25 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_71, %arg194_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf193
triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_35 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_35', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 163840, 'x': 81920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_35(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 80
    xnumel = 256
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 256*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 80*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mx/cmxluadlqdzlm4zlqy3nvpluatyqfc7b4prxowot23tntvx2rcv2.py
# Topologically Sorted Source Nodes: [x_148, cat_1], Original ATen: [aten.silu, aten.cat]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   x_148 => add_114, div_23, exp_23, neg_23
# Graph fragment:
#   %add_78 : Tensor "f32[1, 64, 16, 16][16384, 1, 1024, 64]cuda:0" = PlaceHolder[target=add_78]
#   %add_113 : Tensor "f32[1, 64, 16, 16][16384, 1, 1024, 64]cuda:0" = PlaceHolder[target=add_113]
#   %neg_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_113,), kwargs = {})
#   %exp_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_23,), kwargs = {})
#   %add_114 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_23, 1), kwargs = {})
#   %div_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_113, %add_114), kwargs = {})
#   %cat_1 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_78, %div_23], 1), kwargs = {})
#   return %cat_1
triton_poi_fused_cat_silu_36 = async_compile.triton('triton_poi_fused_cat_silu_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_silu_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 393216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_silu_36(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x1 = xindex // 128
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 64, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (64*x1 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 128, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (64*x1 + ((-64) + x0)), tmp8, eviction_policy='evict_last', other=0.0)
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp8, tmp16, tmp17)
    tmp19 = tl.where(tmp6, tmp7, tmp18)
    tl.store(out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tv/ctvqpzwk27p4ao46mne6azpz5t3pe7uutvceiz2ccijt5qrhtwtd.py
# Topologically Sorted Source Nodes: [x_148, cat_1, x_149], Original ATen: [aten.silu, aten.cat, aten.convolution]
# Source node to ATen node mapping:
#   cat_1 => cat_1
#   x_148 => add_114, div_23, exp_23, neg_23
#   x_149 => convolution_26
# Graph fragment:
#   %arg199_1 : Tensor "f32[64, 128, 3, 3][1152, 9, 3, 1]cuda:0" = PlaceHolder[target=arg199_1]
#   %neg_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_113,), kwargs = {})
#   %exp_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_23,), kwargs = {})
#   %add_114 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_23, 1), kwargs = {})
#   %div_23 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_113, %add_114), kwargs = {})
#   %cat_1 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_78, %div_23], 1), kwargs = {})
#   %convolution_26 : Tensor "f32[1, 64, 16, 16][16384, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_1, %arg199_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf197
triton_poi_fused_cat_convolution_silu_37 = async_compile.triton('triton_poi_fused_cat_convolution_silu_37', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_cat_convolution_silu_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 589824, 'x': 294912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_silu_37(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 8192
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 128)
    y1 = yindex // 128
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 128*x2 + 1152*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cq/ccq2bdxl4oglubyqhnfdr77dr7mauezbfi5pfepoxk7wceqgbahp.py
# Topologically Sorted Source Nodes: [x_153, x_154], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_153 => add_118, add_119, mul_78, mul_79, rsqrt_39, sub_39, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, unsqueeze_206, unsqueeze_207
#   x_154 => add_120, div_25, exp_25, neg_25
# Graph fragment:
#   %convolution_27 : Tensor "f32[1, 128, 16, 16][32768, 1, 2048, 128]cuda:0" = PlaceHolder[target=convolution_27]
#   %arg205_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %arg206_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg206_1]
#   %arg207_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg207_1]
#   %arg208_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg208_1]
#   %add_119 : Tensor "f32[1, 128, 16, 16][32768, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_119]
#   %unsqueeze_200 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg205_1, -1), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, -1), kwargs = {})
#   %sub_39 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_27, %unsqueeze_201), kwargs = {})
#   %add_118 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg206_1, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_39, -1), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_202, -1), kwargs = {})
#   %mul_78 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %unsqueeze_203), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, -1), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, -1), kwargs = {})
#   %mul_79 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_78, %unsqueeze_205), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg208_1, -1), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, -1), kwargs = {})
#   %add_119 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_79, %unsqueeze_207), kwargs = {})
#   %neg_25 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_119,), kwargs = {})
#   %exp_25 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_25,), kwargs = {})
#   %add_120 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_25, 1), kwargs = {})
#   %div_25 : Tensor "f32[1, 128, 16, 16][32768, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_119, %add_120), kwargs = {})
#   return %add_119,%div_25
triton_poi_fused__native_batch_norm_legit_no_training_silu_38 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 395264}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_38(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7v/c7vppcrlbxg7eshcv2hd5dxfekuyuiedg4nkdrewhmcyea5ygkhj.py
# Topologically Sorted Source Nodes: [x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_156 => add_121, add_122, mul_80, mul_81, rsqrt_40, sub_40, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, unsqueeze_212, unsqueeze_213, unsqueeze_214, unsqueeze_215
#   x_157 => add_123, div_26, exp_26, neg_26
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 128, 8, 8][8192, 1, 1024, 128]cuda:0" = PlaceHolder[target=convolution_28]
#   %arg210_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg210_1]
#   %arg211_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg211_1]
#   %arg212_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %arg213_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %add_122 : Tensor "f32[1, 128, 8, 8][8192, 1, 1024, 128]cuda:0" = PlaceHolder[target=add_122]
#   %unsqueeze_208 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg210_1, -1), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_208, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_28, %unsqueeze_209), kwargs = {})
#   %add_121 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg211_1, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_40, -1), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_211), kwargs = {})
#   %unsqueeze_212 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, -1), kwargs = {})
#   %unsqueeze_213 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_212, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_213), kwargs = {})
#   %unsqueeze_214 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg213_1, -1), kwargs = {})
#   %unsqueeze_215 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_214, -1), kwargs = {})
#   %add_122 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_215), kwargs = {})
#   %neg_26 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_122,), kwargs = {})
#   %exp_26 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_26,), kwargs = {})
#   %add_123 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_26, 1), kwargs = {})
#   %div_26 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_122, %add_123), kwargs = {})
#   return %add_122,%div_26
triton_poi_fused__native_batch_norm_legit_no_training_silu_39 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_39', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 100352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ho/choojybw54jxtbnpyc63q2giesv4x6kmbneu6ak3igebucmqop35.py
# Topologically Sorted Source Nodes: [x_159], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_159 => add_124, add_125, mul_82, mul_83, rsqrt_41, sub_41, unsqueeze_216, unsqueeze_217, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223
# Graph fragment:
#   %convolution_29 : Tensor "f32[1, 80, 8, 8][5120, 1, 640, 80]cuda:0" = PlaceHolder[target=convolution_29]
#   %arg215_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg215_1]
#   %arg216_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg216_1]
#   %arg217_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %arg218_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %unsqueeze_216 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg215_1, -1), kwargs = {})
#   %unsqueeze_217 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_216, -1), kwargs = {})
#   %sub_41 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_29, %unsqueeze_217), kwargs = {})
#   %add_124 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg216_1, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_124,), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_41, -1), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_218, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %unsqueeze_219), kwargs = {})
#   %unsqueeze_220 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg217_1, -1), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_220, -1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_221), kwargs = {})
#   %unsqueeze_222 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, -1), kwargs = {})
#   %unsqueeze_223 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_222, -1), kwargs = {})
#   %add_125 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_223), kwargs = {})
#   return %add_125
triton_poi_fused__native_batch_norm_legit_no_training_40 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_40', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 62720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_40(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5120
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


# kernel path: /workspace/work/survey/cache/c5/cc5zfelkl6smm5zn4yauj3xmuvpni7tctj5p6wwcd2unpexmihfc.py
# Topologically Sorted Source Nodes: [x_160], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x_160 => convolution_30
# Graph fragment:
#   %arg219_1 : Tensor "f32[80, 80, 3, 3][720, 9, 3, 1]cuda:0" = PlaceHolder[target=arg219_1]
#   %convolution_30 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_125, %arg219_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf209
triton_poi_fused_convolution_41 = async_compile.triton('triton_poi_fused_convolution_41', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 460800, 'x': 230400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_41(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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
    y0 = (yindex % 80)
    y1 = yindex // 80
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 80*x2 + 720*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c4/cc4wy4wqmzv7pt6irhc7yxwn42tnnqfsuyedktffqgga6x74rws2.py
# Topologically Sorted Source Nodes: [x_161, x_162], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_161 => add_126, add_127, mul_84, mul_85, rsqrt_42, sub_42, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, unsqueeze_230, unsqueeze_231
#   x_162 => add_128, div_27, exp_27, neg_27
# Graph fragment:
#   %convolution_30 : Tensor "f32[1, 80, 8, 8][5120, 1, 640, 80]cuda:0" = PlaceHolder[target=convolution_30]
#   %arg220_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg220_1]
#   %arg221_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg221_1]
#   %arg222_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg222_1]
#   %arg223_1 : Tensor "f32[80][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %add_127 : Tensor "f32[1, 80, 8, 8][5120, 1, 640, 80]cuda:0" = PlaceHolder[target=add_127]
#   %unsqueeze_224 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg220_1, -1), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_30, %unsqueeze_225), kwargs = {})
#   %add_126 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg221_1, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[80][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_126,), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_42, -1), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_226, -1), kwargs = {})
#   %mul_84 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_227), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg222_1, -1), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, -1), kwargs = {})
#   %mul_85 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %unsqueeze_229), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[80, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg223_1, -1), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[80, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, -1), kwargs = {})
#   %add_127 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %unsqueeze_231), kwargs = {})
#   %neg_27 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_127,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_27,), kwargs = {})
#   %add_128 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_127, %add_128), kwargs = {})
#   return %add_127,%div_27
triton_poi_fused__native_batch_norm_legit_no_training_silu_42 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 62720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 5120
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zw/czwbpb2phkqgigubzmkwzrqoe7yzfvreyt23elvcgwpi3aibc4bo.py
# Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, layer_norm_14], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_14 => add_129, add_130, clone_21, mul_86, mul_87, rsqrt_43, sub_43, var_mean_14
#   reshape_22 => view_72
#   reshape_23 => clone_20, view_73
#   transpose_15 => permute_45
#   x_164 => permute_44
#   x_165 => view_74
# Graph fragment:
#   %convolution_31 : Tensor "f32[1, 96, 8, 8][6144, 1, 768, 96]cuda:0" = PlaceHolder[target=convolution_31]
#   %getitem_71 : Tensor "f32[4, 16, 1][1, 4, 64]cuda:0" = PlaceHolder[target=getitem_71]
#   %buf215 : Tensor "f32[4, 16, 1][1, 4, 64]cuda:0" = PlaceHolder[target=buf215]
#   %arg225_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %arg226_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg226_1]
#   %view_72 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_31, [384, 2, 4, 2]), kwargs = {})
#   %permute_44 : Tensor "f32[384, 4, 2, 2][16, 2, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_72, [0, 2, 1, 3]), kwargs = {})
#   %clone_20 : Tensor "f32[384, 4, 2, 2][16, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_44,), kwargs = {memory_format: torch.contiguous_format})
#   %view_73 : Tensor "f32[1, 96, 16, 4][6144, 64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_20, [1, 96, 16, 4]), kwargs = {})
#   %permute_45 : Tensor "f32[1, 4, 16, 96][6144, 1, 4, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_73, [0, 3, 2, 1]), kwargs = {})
#   %view_74 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_45, [4, 16, 96]), kwargs = {})
#   %clone_21 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%view_74,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_21, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_43 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_21, %getitem_71), kwargs = {})
#   %add_129 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_70, 1e-05), kwargs = {})
#   %rsqrt_43 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_129,), kwargs = {})
#   %mul_86 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %rsqrt_43), kwargs = {})
#   %mul_87 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %arg225_1), kwargs = {})
#   %add_130 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %arg226_1), kwargs = {})
#   return %getitem_71,%buf215,%add_130
triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_43 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 74496}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_43(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    r0_2 = r0_index
    x0 = (xindex % 4)
    x1 = xindex // 4
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 96*((x0 % 2)) + 192*((x1 % 4)) + 768*(x0 // 2) + 1536*(x1 // 4)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 96.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_2 + 96*x1 + 1536*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iq/ciqoy4keikrbdn7kfxgxxqhbpowb6u4ykoxv7gpyxmaur63a2bxh.py
# Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, x_168, x_170, layer_norm_15], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_15 => add_132, add_133, clone_22, mul_88, mul_89, rsqrt_44, sub_44, var_mean_15
#   reshape_22 => view_72
#   reshape_23 => clone_20, view_73
#   transpose_15 => permute_45
#   x_164 => permute_44
#   x_165 => view_74
#   x_168 => add_tensor_8, view_80
#   x_170 => add_131
# Graph fragment:
#   %convolution_31 : Tensor "f32[1, 96, 8, 8][6144, 1, 768, 96]cuda:0" = PlaceHolder[target=convolution_31]
#   %arg230_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg230_1]
#   %mm_default_8 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_8]
#   %getitem_80 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=getitem_80]
#   %buf226 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=buf226]
#   %arg231_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg231_1]
#   %arg232_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg232_1]
#   %view_72 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_31, [384, 2, 4, 2]), kwargs = {})
#   %permute_44 : Tensor "f32[384, 4, 2, 2][16, 2, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_72, [0, 2, 1, 3]), kwargs = {})
#   %clone_20 : Tensor "f32[384, 4, 2, 2][16, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_44,), kwargs = {memory_format: torch.contiguous_format})
#   %view_73 : Tensor "f32[1, 96, 16, 4][6144, 64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_20, [1, 96, 16, 4]), kwargs = {})
#   %permute_45 : Tensor "f32[1, 4, 16, 96][6144, 1, 4, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_73, [0, 3, 2, 1]), kwargs = {})
#   %view_74 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_45, [4, 16, 96]), kwargs = {})
#   %add_tensor_8 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg230_1, %mm_default_8), kwargs = {})
#   %view_80 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [4, 16, 96]), kwargs = {})
#   %add_131 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_74, %view_80), kwargs = {})
#   %clone_22 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_131,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_22, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_22, %getitem_80), kwargs = {})
#   %add_132 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_79, 1e-05), kwargs = {})
#   %rsqrt_44 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_132,), kwargs = {})
#   %mul_88 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_44), kwargs = {})
#   %mul_89 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_88, %arg231_1), kwargs = {})
#   %add_133 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %arg232_1), kwargs = {})
#   return %getitem_80,%buf226,%add_133
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_44 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_44(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    r0_2 = r0_index
    x0 = (xindex % 16)
    x1 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 96*((x1 % 2)) + 192*((x0 % 4)) + 768*(x1 // 2) + 1536*(x0 // 4)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 96.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 96*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vu/cvu5nylht4od4gt6okx5qqr73jih4bur3psxb2swgtr7cdlsfxeg.py
# Topologically Sorted Source Nodes: [x_171, x_172], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
# Source node to ATen node mapping:
#   x_171 => add_tensor_7, view_82
#   x_172 => add_134, div_28, exp_28, neg_28
# Graph fragment:
#   %arg234_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg234_1]
#   %mm_default_7 : Tensor "f32[64, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_7]
#   %add_tensor_7 : Tensor "f32[64, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg234_1, %mm_default_7), kwargs = {})
#   %view_82 : Tensor "f32[4, 16, 192][3072, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_7, [4, 16, 192]), kwargs = {})
#   %neg_28 : Tensor "f32[4, 16, 192][3072, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_82,), kwargs = {})
#   %exp_28 : Tensor "f32[4, 16, 192][3072, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_28,), kwargs = {})
#   %add_134 : Tensor "f32[4, 16, 192][3072, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_28, 1), kwargs = {})
#   %div_28 : Tensor "f32[4, 16, 192][3072, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_82, %add_134), kwargs = {})
#   return %div_28
triton_poi_fused__unsafe_view_addmm_silu_45 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_silu_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_silu_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 148224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_silu_45(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12288
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 192)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_out_ptr0 + (x2), None)
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sq/csqd4lfprq5nebgzo7ofdrak7wblil4yknriok3mzhnompclqru5.py
# Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, x_168, x_170, x_174, x_176, layer_norm_16], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_16 => add_136, add_137, clone_23, mul_90, mul_91, rsqrt_45, sub_45, var_mean_16
#   reshape_22 => view_72
#   reshape_23 => clone_20, view_73
#   transpose_15 => permute_45
#   x_164 => permute_44
#   x_165 => view_74
#   x_168 => add_tensor_8, view_80
#   x_170 => add_131
#   x_174 => add_tensor_6, view_84
#   x_176 => add_135
# Graph fragment:
#   %convolution_31 : Tensor "f32[1, 96, 8, 8][6144, 1, 768, 96]cuda:0" = PlaceHolder[target=convolution_31]
#   %arg230_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg230_1]
#   %mm_default_8 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_8]
#   %arg236_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %mm_default_6 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %add_135 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=add_135]
#   %getitem_82 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=getitem_82]
#   %buf234 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=buf234]
#   %arg237_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %arg238_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg238_1]
#   %view_72 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_31, [384, 2, 4, 2]), kwargs = {})
#   %permute_44 : Tensor "f32[384, 4, 2, 2][16, 2, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_72, [0, 2, 1, 3]), kwargs = {})
#   %clone_20 : Tensor "f32[384, 4, 2, 2][16, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_44,), kwargs = {memory_format: torch.contiguous_format})
#   %view_73 : Tensor "f32[1, 96, 16, 4][6144, 64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_20, [1, 96, 16, 4]), kwargs = {})
#   %permute_45 : Tensor "f32[1, 4, 16, 96][6144, 1, 4, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_73, [0, 3, 2, 1]), kwargs = {})
#   %view_74 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_45, [4, 16, 96]), kwargs = {})
#   %add_tensor_8 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg230_1, %mm_default_8), kwargs = {})
#   %view_80 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [4, 16, 96]), kwargs = {})
#   %add_131 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_74, %view_80), kwargs = {})
#   %add_tensor_6 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg236_1, %mm_default_6), kwargs = {})
#   %view_84 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [4, 16, 96]), kwargs = {})
#   %add_135 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_131, %view_84), kwargs = {})
#   %clone_23 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_135,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_23, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_45 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_23, %getitem_82), kwargs = {})
#   %add_136 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_81, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_136,), kwargs = {})
#   %mul_90 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %rsqrt_45), kwargs = {})
#   %mul_91 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_90, %arg237_1), kwargs = {})
#   %add_137 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_91, %arg238_1), kwargs = {})
#   return %add_135,%getitem_82,%buf234,%add_137
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_46 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 173568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    r0_2 = r0_index
    x0 = (xindex % 16)
    x1 = xindex // 16
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_2 + 96*((x1 % 2)) + 192*((x0 % 4)) + 768*(x1 // 2) + 1536*(x0 // 4)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 96.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_2 + 96*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_2 + 96*x3), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/us/cus5ybjrpk4hrmqna26b45xml7lf6vjtoxaan4bivpl6s3uc2rmg.py
# Topologically Sorted Source Nodes: [x_179, x_181, layer_norm_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_17 => add_139, add_140, clone_24, mul_92, mul_93, rsqrt_46, sub_46, var_mean_17
#   x_179 => add_tensor_5, view_90
#   x_181 => add_138
# Graph fragment:
#   %add_135 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=add_135]
#   %arg242_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %mm_default_5 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %getitem_91 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=getitem_91]
#   %buf245 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=buf245]
#   %arg243_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg243_1]
#   %arg244_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg244_1]
#   %add_tensor_5 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg242_1, %mm_default_5), kwargs = {})
#   %view_90 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [4, 16, 96]), kwargs = {})
#   %add_138 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_135, %view_90), kwargs = {})
#   %clone_24 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_138,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_24, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_46 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_24, %getitem_91), kwargs = {})
#   %add_139 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_90, 1e-05), kwargs = {})
#   %rsqrt_46 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_139,), kwargs = {})
#   %mul_92 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %rsqrt_46), kwargs = {})
#   %mul_93 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_92, %arg243_1), kwargs = {})
#   %add_140 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %arg244_1), kwargs = {})
#   return %getitem_91,%buf245,%add_140
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 96.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 96*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vx/cvxyvinoc7evso5yufp3dtdvf7l4dkuty363cataes6wg4ujvvpc.py
# Topologically Sorted Source Nodes: [x_179, x_181, x_185, x_187, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_18 => add_143, add_144, clone_25, mul_94, mul_95, rsqrt_47, sub_47, var_mean_18
#   x_179 => add_tensor_5, view_90
#   x_181 => add_138
#   x_185 => add_tensor_3, view_94
#   x_187 => add_142
# Graph fragment:
#   %add_135 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=add_135]
#   %arg242_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %mm_default_5 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %arg248_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg248_1]
#   %mm_default_3 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %add_142 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=add_142]
#   %getitem_93 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=getitem_93]
#   %buf253 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=buf253]
#   %arg249_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg249_1]
#   %arg250_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg250_1]
#   %add_tensor_5 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg242_1, %mm_default_5), kwargs = {})
#   %view_90 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [4, 16, 96]), kwargs = {})
#   %add_138 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_135, %view_90), kwargs = {})
#   %add_tensor_3 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg248_1, %mm_default_3), kwargs = {})
#   %view_94 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [4, 16, 96]), kwargs = {})
#   %add_142 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_138, %view_94), kwargs = {})
#   %clone_25 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_142,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_25, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_47 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_25, %getitem_93), kwargs = {})
#   %add_143 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_92, 1e-05), kwargs = {})
#   %rsqrt_47 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_143,), kwargs = {})
#   %mul_94 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %rsqrt_47), kwargs = {})
#   %mul_95 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_94, %arg249_1), kwargs = {})
#   %add_144 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %arg250_1), kwargs = {})
#   return %add_142,%getitem_93,%buf253,%add_144
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_48 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_48', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 173568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_48(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp33 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 96.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 96*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 96*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x5/cx5ktpcike6zyqunornnzpoazxvqpk7drxozhvbf5blzpcqj2nzo.py
# Topologically Sorted Source Nodes: [x_190, x_192, x_196, x_198, x_199], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_190 => add_tensor_2, view_100
#   x_192 => add_145
#   x_196 => add_tensor, view_104
#   x_198 => add_149
#   x_199 => clone_27, var_mean_20
# Graph fragment:
#   %add_142 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=add_142]
#   %arg254_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg254_1]
#   %mm_default_2 : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %arg260_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg260_1]
#   %mm_default : Tensor "f32[64, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %clone_27 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=clone_27]
#   %add_tensor_2 : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg254_1, %mm_default_2), kwargs = {})
#   %view_100 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [4, 16, 96]), kwargs = {})
#   %add_145 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_142, %view_100), kwargs = {})
#   %add_tensor : Tensor "f32[64, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg260_1, %mm_default), kwargs = {})
#   %view_104 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [4, 16, 96]), kwargs = {})
#   %add_149 : Tensor "f32[4, 16, 96][1, 4, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_145, %view_104), kwargs = {})
#   %clone_27 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%add_149,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_27, [2]), kwargs = {correction: 0, keepdim: True})
#   return %clone_27,%getitem_104,%buf272
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_49 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_49', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 1024, 'r0_': 123648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_49(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_1 + 96*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wu/cwu4r7mqf4v5yjnpu47k4ulkqq7emtdakyh4ehkmhl7egwuodcre.py
# Topologically Sorted Source Nodes: [x_199, x_200, transpose_19, x_201, transpose_20, x_202], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
# Source node to ATen node mapping:
#   transpose_19 => permute_64
#   transpose_20 => permute_65
#   x_199 => add_150, add_151, mul_98, mul_99, rsqrt_49, sub_49, var_mean_20
#   x_200 => view_105
#   x_201 => clone_28, view_106
#   x_202 => clone_29
# Graph fragment:
#   %clone_27 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0" = PlaceHolder[target=clone_27]
#   %getitem_104 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=getitem_104]
#   %buf272 : Tensor "f32[4, 16, 1][16, 1, 64]cuda:0" = PlaceHolder[target=buf272]
#   %arg261_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg261_1]
#   %arg262_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg262_1]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_27, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_49 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_27, %getitem_104), kwargs = {})
#   %add_150 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_103, 1e-05), kwargs = {})
#   %rsqrt_49 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_150,), kwargs = {})
#   %mul_98 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %rsqrt_49), kwargs = {})
#   %mul_99 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, %arg261_1), kwargs = {})
#   %add_151 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %arg262_1), kwargs = {})
#   %view_105 : Tensor "f32[1, 4, 16, 96][6144, 1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_151, [1, 4, 16, -1]), kwargs = {})
#   %permute_64 : Tensor "f32[1, 96, 16, 4][6144, 1, 96, 1536]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_105, [0, 3, 2, 1]), kwargs = {})
#   %clone_28 : Tensor "f32[1, 96, 16, 4][6144, 64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_64,), kwargs = {memory_format: torch.contiguous_format})
#   %view_106 : Tensor "f32[384, 4, 2, 2][16, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_28, [384, 4, 2, 2]), kwargs = {})
#   %permute_65 : Tensor "f32[384, 2, 4, 2][16, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_106, [0, 2, 1, 3]), kwargs = {})
#   %clone_29 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_65,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_29
triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_50 = async_compile.triton('triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4, 'x': 2048}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_50', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 24576, 'x': 1280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_50(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4
    xnumel = 1536
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = (xindex % 4)
    x3 = xindex // 4
    y4 = yindex
    x5 = xindex
    y0 = (yindex % 2)
    y1 = yindex // 2
    tmp0 = tl.load(in_ptr0 + (96*(((x2 + 4*x3) % 16)) + 1536*y4 + (x3 // 4)), xmask & ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (16*y4 + ((x5 % 16))), xmask & ymask)
    tmp3 = tl.load(in_ptr2 + (16*y4 + ((x5 % 16))), xmask & ymask)
    tmp10 = tl.load(in_ptr3 + (x3 // 4), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x3 // 4), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 96.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (y0 + 2*x2 + 8*y1 + 16*x3), tmp13, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7j/c7jyyreapnnrd3bgh2at4wckabqikdxcdoh7ayoslwm6o4zf5xwn.py
# Topologically Sorted Source Nodes: [x_199, x_200, transpose_19, x_201, transpose_20, x_202, x_203], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   transpose_19 => permute_64
#   transpose_20 => permute_65
#   x_199 => add_150, add_151, mul_98, mul_99, rsqrt_49, sub_49, var_mean_20
#   x_200 => view_105
#   x_201 => clone_28, view_106
#   x_202 => clone_29, view_107
#   x_203 => convolution_32
# Graph fragment:
#   %clone_29 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0" = PlaceHolder[target=clone_29]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_27, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_49 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_27, %getitem_104), kwargs = {})
#   %add_150 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_103, 1e-05), kwargs = {})
#   %rsqrt_49 : Tensor "f32[4, 16, 1][16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_150,), kwargs = {})
#   %mul_98 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %rsqrt_49), kwargs = {})
#   %mul_99 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, %arg261_1), kwargs = {})
#   %add_151 : Tensor "f32[4, 16, 96][1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %arg262_1), kwargs = {})
#   %view_105 : Tensor "f32[1, 4, 16, 96][6144, 1536, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_151, [1, 4, 16, -1]), kwargs = {})
#   %permute_64 : Tensor "f32[1, 96, 16, 4][6144, 1, 96, 1536]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_105, [0, 3, 2, 1]), kwargs = {})
#   %clone_28 : Tensor "f32[1, 96, 16, 4][6144, 64, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_64,), kwargs = {memory_format: torch.contiguous_format})
#   %view_106 : Tensor "f32[384, 4, 2, 2][16, 4, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_28, [384, 4, 2, 2]), kwargs = {})
#   %permute_65 : Tensor "f32[384, 2, 4, 2][16, 2, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_106, [0, 2, 1, 3]), kwargs = {})
#   %clone_29 : Tensor "f32[384, 2, 4, 2][16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_65,), kwargs = {memory_format: torch.contiguous_format})
#   %view_107 : Tensor "f32[1, 96, 8, 8][6144, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_29, [1, 96, 8, 8]), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_107, %arg263_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf275
triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_51 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_51', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 49152, 'x': 24576}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_51(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 96
    xnumel = 64
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 64*y0), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 96*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/aq/caqx3lo22x7p7nyzgb5ysmgckb7xn6o2dxdxlkulbfgaaayd3zqx.py
# Topologically Sorted Source Nodes: [x_205, cat_2], Original ATen: [aten.silu, aten.cat]
# Source node to ATen node mapping:
#   cat_2 => cat_2
#   x_205 => add_154, div_31, exp_31, neg_31
# Graph fragment:
#   %add_125 : Tensor "f32[1, 80, 8, 8][5120, 1, 640, 80]cuda:0" = PlaceHolder[target=add_125]
#   %add_153 : Tensor "f32[1, 80, 8, 8][5120, 1, 640, 80]cuda:0" = PlaceHolder[target=add_153]
#   %neg_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_153,), kwargs = {})
#   %exp_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_31,), kwargs = {})
#   %add_154 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_31, 1), kwargs = {})
#   %div_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_153, %add_154), kwargs = {})
#   %cat_2 : Tensor "f32[1, 160, 8, 8][10240, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_125, %div_31], 1), kwargs = {})
#   return %cat_2
triton_poi_fused_cat_silu_52 = async_compile.triton('triton_poi_fused_cat_silu_52', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_silu_52', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 122880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_silu_52(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10240
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 160)
    x1 = xindex // 160
    x2 = xindex
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 80, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (80*x1 + (x0)), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 160, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (80*x1 + ((-80) + x0)), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp8, tmp16, tmp17)
    tmp19 = tl.where(tmp6, tmp7, tmp18)
    tl.store(out_ptr0 + (x2), tmp19, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ai/cairfwmjgcdgsh6ldwgwudyl7l52bk3bzo5wapjwuvjfp44wjlrf.py
# Topologically Sorted Source Nodes: [x_205, cat_2, x_206], Original ATen: [aten.silu, aten.cat, aten.convolution]
# Source node to ATen node mapping:
#   cat_2 => cat_2
#   x_205 => add_154, div_31, exp_31, neg_31
#   x_206 => convolution_33
# Graph fragment:
#   %arg268_1 : Tensor "f32[80, 160, 3, 3][1440, 9, 3, 1]cuda:0" = PlaceHolder[target=arg268_1]
#   %neg_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_153,), kwargs = {})
#   %exp_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_31,), kwargs = {})
#   %add_154 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_31, 1), kwargs = {})
#   %div_31 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_153, %add_154), kwargs = {})
#   %cat_2 : Tensor "f32[1, 160, 8, 8][10240, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%add_125, %div_31], 1), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 80, 8, 8][5120, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%cat_2, %arg268_1, None, [1, 1], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf279
triton_poi_fused_cat_convolution_silu_53 = async_compile.triton('triton_poi_fused_cat_convolution_silu_53', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_cat_convolution_silu_53', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 921600, 'x': 460800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_convolution_silu_53(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 12800
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 160)
    y1 = yindex // 160
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 160*x2 + 1440*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/im/cimg6ddy4g2twpof3xrwz6naydowsdc6eir3k253z75kem52l2ft.py
# Topologically Sorted Source Nodes: [x_210, x_211, x_212], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
# Source node to ATen node mapping:
#   x_210 => add_158, add_159, mul_104, mul_105, rsqrt_52, sub_52, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251, unsqueeze_252, unsqueeze_253, unsqueeze_254, unsqueeze_255
#   x_211 => add_160, div_33, exp_33, neg_33
#   x_212 => mean
# Graph fragment:
#   %convolution_34 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=convolution_34]
#   %arg274_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg274_1]
#   %arg275_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg275_1]
#   %arg276_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg276_1]
#   %arg277_1 : Tensor "f32[320][1]cuda:0" = PlaceHolder[target=arg277_1]
#   %add_159 : Tensor "f32[1, 320, 8, 8][20480, 1, 2560, 320]cuda:0" = PlaceHolder[target=add_159]
#   %buf285 : Tensor "f32[1, 320, 1, 1][320, 1, 320, 320]cuda:0" = PlaceHolder[target=buf285]
#   %unsqueeze_248 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg274_1, -1), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, -1), kwargs = {})
#   %sub_52 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_34, %unsqueeze_249), kwargs = {})
#   %add_158 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg275_1, 1e-05), kwargs = {})
#   %rsqrt_52 : Tensor "f32[320][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_158,), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_52, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %mul_104 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %unsqueeze_251), kwargs = {})
#   %unsqueeze_252 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg276_1, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %mul_105 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_104, %unsqueeze_253), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[320, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg277_1, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[320, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %add_159 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_105, %unsqueeze_255), kwargs = {})
#   %neg_33 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_159,), kwargs = {})
#   %exp_33 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_33,), kwargs = {})
#   %add_160 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_33, 1), kwargs = {})
#   %div_33 : Tensor "f32[1, 320, 8, 8][20480, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_159, %add_160), kwargs = {})
#   %mean : Tensor "f32[1, 320, 1, 1][320, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%div_33, [-1, -2], True), kwargs = {})
#   return %add_159,%buf285,%mean
triton_per_fused__native_batch_norm_legit_no_training_mean_silu_54 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_silu_54', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_out_ptr1': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_silu_54', 'mutated_arg_names': ['in_out_ptr0', 'in_out_ptr1'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 89600, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_silu_54(in_out_ptr0, in_out_ptr1, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 320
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
    tmp0 = tl.load(in_out_ptr0 + (x0 + 320*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1 = args
        args.clear()
        assert_size_stride(arg1_1, (1, 3, 256, 256), (196608, 65536, 256, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg1_1 = copy_if_misaligned(arg1_1)
            buf0 = empty_strided_cuda((1, 3, 256, 256), (196608, 1, 768, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg1_1, buf0, 3, 65536, stream=raw_stream0)
            del arg1_1
            assert_size_stride(arg0_1, (16, 3, 3, 3), (27, 9, 3, 1), 'input')
            buf1 = empty_strided_cuda((16, 3, 3, 3), (27, 1, 9, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 48, 9, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 16, 128, 128), (262144, 1, 2048, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg2_1, arg3_1, arg4_1, arg5_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf3 = buf2; del buf2  # reuse
            buf4 = buf3; del buf3  # reuse
            # Topologically Sorted Source Nodes: [x_1, x_2], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_2.run(buf4, arg2_1, arg3_1, arg4_1, arg5_1, 262144, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del arg4_1
            del arg5_1
            assert_size_stride(arg6_1, (32, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_2, x_3], Original ATen: [aten.silu, aten.convolution]
            buf5 = extern_kernels.convolution(buf4, arg6_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf5, (1, 32, 128, 128), (524288, 1, 4096, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1, arg10_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = buf5; del buf5  # reuse
            buf7 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [x_4, x_5], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_3.run(buf7, arg7_1, arg8_1, arg9_1, arg10_1, 524288, stream=raw_stream0)
            del arg10_1
            del arg7_1
            del arg8_1
            del arg9_1
            assert_size_stride(arg11_1, (32, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_5, x_6], Original ATen: [aten.silu, aten.convolution]
            buf8 = extern_kernels.convolution(buf7, arg11_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=32, bias=None)
            assert_tensor_metadata(buf8, (1, 32, 128, 128), (524288, 1, 4096, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg11_1
            del buf7
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1, arg15_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf9 = buf8; del buf8  # reuse
            buf10 = buf9; del buf9  # reuse
            # Topologically Sorted Source Nodes: [x_7, x_8], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_3.run(buf10, arg12_1, arg13_1, arg14_1, arg15_1, 524288, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del arg14_1
            del arg15_1
            assert_size_stride(arg16_1, (16, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_8, x_9], Original ATen: [aten.silu, aten.convolution]
            buf11 = extern_kernels.convolution(buf10, arg16_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf11, (1, 16, 128, 128), (262144, 1, 2048, 16), torch.float32, 'torch.ops.aten.convolution.default')
            del arg16_1
            del buf10
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((16, ), (16, ), (16, ), (16, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf12 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [x_10, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_4.run(buf12, arg17_1, arg18_1, arg19_1, arg20_1, buf4, 262144, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            del buf4
            assert_size_stride(arg21_1, (32, 16, 1, 1), (16, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_10, x_11, x_12], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf13 = extern_kernels.convolution(buf12, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf13, (1, 32, 128, 128), (524288, 1, 4096, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf12
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1, arg25_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf14 = buf13; del buf13  # reuse
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [x_13, x_14], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_3.run(buf15, arg22_1, arg23_1, arg24_1, arg25_1, 524288, stream=raw_stream0)
            del arg22_1
            del arg23_1
            del arg24_1
            del arg25_1
            assert_size_stride(arg26_1, (32, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14, x_15], Original ATen: [aten.silu, aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg26_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=32, bias=None)
            assert_tensor_metadata(buf16, (1, 32, 64, 64), (131072, 1, 2048, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg26_1
            del buf15
            assert_size_stride_grouped((arg27_1, arg28_1, arg29_1, arg30_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [x_16, x_17], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_5.run(buf18, arg27_1, arg28_1, arg29_1, arg30_1, 131072, stream=raw_stream0)
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            assert_size_stride(arg31_1, (24, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_17, x_18], Original ATen: [aten.silu, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg31_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf19, (1, 24, 64, 64), (98304, 1, 1536, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_6.run(buf20, arg32_1, arg33_1, arg34_1, arg35_1, 98304, stream=raw_stream0)
            del arg32_1
            del arg33_1
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (48, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_20], Original ATen: [aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg36_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 48, 64, 64), (196608, 1, 3072, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf22 = buf21; del buf21  # reuse
            buf23 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [x_21, x_22], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_7.run(buf23, arg37_1, arg38_1, arg39_1, arg40_1, 196608, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            del arg40_1
            assert_size_stride(arg41_1, (48, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_22, x_23], Original ATen: [aten.silu, aten.convolution]
            buf24 = extern_kernels.convolution(buf23, arg41_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=48, bias=None)
            assert_tensor_metadata(buf24, (1, 48, 64, 64), (196608, 1, 3072, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            del buf23
            assert_size_stride_grouped((arg42_1, arg43_1, arg44_1, arg45_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf25 = buf24; del buf24  # reuse
            buf26 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [x_24, x_25], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_7.run(buf26, arg42_1, arg43_1, arg44_1, arg45_1, 196608, stream=raw_stream0)
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            assert_size_stride(arg46_1, (24, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_25, x_26], Original ATen: [aten.silu, aten.convolution]
            buf27 = extern_kernels.convolution(buf26, arg46_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (1, 24, 64, 64), (98304, 1, 1536, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            del buf26
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1, arg50_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf28 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [x_27, x_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_8.run(buf28, arg47_1, arg48_1, arg49_1, arg50_1, buf20, 98304, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            del buf20
            assert_size_stride(arg51_1, (48, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_29], Original ATen: [aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg51_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 48, 64, 64), (196608, 1, 3072, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            buf31 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [x_30, x_31], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_7.run(buf31, arg52_1, arg53_1, arg54_1, arg55_1, 196608, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride(arg56_1, (48, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_31, x_32], Original ATen: [aten.silu, aten.convolution]
            buf32 = extern_kernels.convolution(buf31, arg56_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=48, bias=None)
            assert_tensor_metadata(buf32, (1, 48, 64, 64), (196608, 1, 3072, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg56_1
            del buf31
            assert_size_stride_grouped((arg57_1, arg58_1, arg59_1, arg60_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = buf32; del buf32  # reuse
            buf34 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [x_33, x_34], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_7.run(buf34, arg57_1, arg58_1, arg59_1, arg60_1, 196608, stream=raw_stream0)
            del arg57_1
            del arg58_1
            del arg59_1
            del arg60_1
            assert_size_stride(arg61_1, (24, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_34, x_35], Original ATen: [aten.silu, aten.convolution]
            buf35 = extern_kernels.convolution(buf34, arg61_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 24, 64, 64), (98304, 1, 1536, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg61_1
            del buf34
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1, arg65_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [x_36, x_37], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_8.run(buf36, arg62_1, arg63_1, arg64_1, arg65_1, buf28, 98304, stream=raw_stream0)
            del arg62_1
            del arg63_1
            del arg64_1
            del arg65_1
            del buf28
            assert_size_stride(arg66_1, (48, 24, 1, 1), (24, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_36, x_37, x_38], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf37 = extern_kernels.convolution(buf36, arg66_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf37, (1, 48, 64, 64), (196608, 1, 3072, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg66_1
            assert_size_stride_grouped((arg67_1, arg68_1, arg69_1, arg70_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf38 = buf37; del buf37  # reuse
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_40], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_7.run(buf39, arg67_1, arg68_1, arg69_1, arg70_1, 196608, stream=raw_stream0)
            del arg67_1
            del arg68_1
            del arg69_1
            del arg70_1
            assert_size_stride(arg71_1, (48, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_40, x_41], Original ATen: [aten.silu, aten.convolution]
            buf40 = extern_kernels.convolution(buf39, arg71_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=48, bias=None)
            assert_tensor_metadata(buf40, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg71_1
            assert_size_stride_grouped((arg72_1, arg73_1, arg74_1, arg75_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf41 = buf40; del buf40  # reuse
            buf42 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [x_42, x_43], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_9.run(buf42, arg72_1, arg73_1, arg74_1, arg75_1, 49152, stream=raw_stream0)
            del arg72_1
            del arg73_1
            del arg74_1
            del arg75_1
            assert_size_stride(arg76_1, (48, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_43, x_44], Original ATen: [aten.silu, aten.convolution]
            buf43 = extern_kernels.convolution(buf42, arg76_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf43, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            del buf42
            assert_size_stride_grouped((arg77_1, arg78_1, arg79_1, arg80_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf44 = buf43; del buf43  # reuse
            # Topologically Sorted Source Nodes: [x_45], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf44, arg77_1, arg78_1, arg79_1, arg80_1, 49152, stream=raw_stream0)
            del arg77_1
            del arg78_1
            del arg79_1
            del arg80_1
            assert_size_stride(arg81_1, (48, 48, 3, 3), (432, 9, 3, 1), 'input')
            buf45 = empty_strided_cuda((48, 48, 3, 3), (432, 1, 144, 48), torch.float32)
            # Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_11.run(arg81_1, buf45, 2304, 9, stream=raw_stream0)
            del arg81_1
            # Topologically Sorted Source Nodes: [x_46], Original ATen: [aten.convolution]
            buf46 = extern_kernels.convolution(buf44, buf45, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf46, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf45
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1, arg85_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf47 = buf46; del buf46  # reuse
            buf48 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [x_47, x_48], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_9.run(buf48, arg82_1, arg83_1, arg84_1, arg85_1, 49152, stream=raw_stream0)
            del arg82_1
            del arg83_1
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (64, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_48, x_49], Original ATen: [aten.silu, aten.convolution]
            buf49 = extern_kernels.convolution(buf48, arg86_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf49, (1, 64, 32, 32), (65536, 1, 2048, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            del buf48
            assert_size_stride_grouped((arg87_1, arg88_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf53 = empty_strided_cuda((4, 256, 64), (16384, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, layer_norm], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_12.run(buf49, arg87_1, arg88_1, buf53, 1024, 64, stream=raw_stream0)
            del arg87_1
            del arg88_1
            assert_size_stride_grouped((arg90_1, arg89_1), ((192, ), (192, 64)), ((1, ), (64, 1)), 'input')
            buf54 = reinterpret_tensor(buf39, (1024, 192), (192, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, layer_norm, linear], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg90_1, reinterpret_tensor(buf53, (1024, 64), (64, 1), 0), reinterpret_tensor(arg89_1, (64, 192), (1, 64), 0), alpha=1, beta=1, out=buf54)
            del arg89_1
            del arg90_1
            # Topologically Sorted Source Nodes: [linear, reshape_3, qkv, unbind, x_52], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf55 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf54, (4, 4, 256, 16), (49152, 16, 192, 1), 0), reinterpret_tensor(buf54, (4, 4, 256, 16), (49152, 16, 192, 1), 64), reinterpret_tensor(buf54, (4, 4, 256, 16), (49152, 16, 192, 1), 128), None, False)
            buf56 = buf55[0]
            assert_tensor_metadata(buf56, (4, 4, 256, 16), (16384, 16, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf56, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf55
            assert_size_stride(arg91_1, (64, 64), (64, 1), 'input')
            buf60 = reinterpret_tensor(buf53, (1024, 64), (64, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [transpose_2, x_53, x_54], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf56, (1024, 64), (64, 1), 0), reinterpret_tensor(arg91_1, (64, 64), (1, 64), 0), out=buf60)
            del arg91_1
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf64 = reinterpret_tensor(buf56, (4, 256, 64), (16384, 64, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, x_54, x_56, layer_norm_1], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_13.run(buf49, arg92_1, buf60, arg93_1, arg94_1, buf64, 1024, 64, stream=raw_stream0)
            del arg93_1
            del arg94_1
            assert_size_stride(arg95_1, (128, 64), (64, 1), 'input')
            buf65 = reinterpret_tensor(buf18, (1024, 128), (128, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, x_54, x_56, layer_norm_1, x_57], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf64, (1024, 64), (64, 1), 0), reinterpret_tensor(arg95_1, (64, 128), (1, 64), 0), out=buf65)
            del arg95_1
            assert_size_stride(arg96_1, (128, ), (1, ), 'input')
            buf66 = reinterpret_tensor(buf65, (4, 256, 128), (32768, 128, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [x_57, x_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_14.run(buf66, arg96_1, 131072, stream=raw_stream0)
            del arg96_1
            assert_size_stride(arg97_1, (64, 128), (128, 1), 'input')
            buf67 = reinterpret_tensor(buf64, (1024, 64), (64, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [x_57, x_58, x_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf66, (1024, 128), (128, 1), 0), reinterpret_tensor(arg97_1, (128, 64), (1, 128), 0), out=buf67)
            del arg97_1
            assert_size_stride_grouped((arg98_1, arg99_1, arg100_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf68 = reinterpret_tensor(buf60, (4, 256, 64), (16384, 64, 1), 0); del buf60  # reuse
            buf72 = empty_strided_cuda((4, 256, 64), (16384, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_50, reshape_1, transpose_1, x_51, x_54, x_56, x_60, x_62, layer_norm_2], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_15.run(buf68, buf49, arg92_1, arg98_1, buf67, arg99_1, arg100_1, buf72, 1024, 64, stream=raw_stream0)
            del arg100_1
            del arg92_1
            del arg98_1
            del arg99_1
            del buf49
            del buf67
            assert_size_stride_grouped((arg102_1, arg101_1), ((192, ), (192, 64)), ((1, ), (64, 1)), 'input')
            buf73 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_2, linear_4], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg102_1, reinterpret_tensor(buf72, (1024, 64), (64, 1), 0), reinterpret_tensor(arg101_1, (64, 192), (1, 64), 0), alpha=1, beta=1, out=buf73)
            del arg101_1
            del arg102_1
            # Topologically Sorted Source Nodes: [linear_4, reshape_5, qkv_1, unbind_1, x_63], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf74 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf73, (4, 4, 256, 16), (49152, 16, 192, 1), 0), reinterpret_tensor(buf73, (4, 4, 256, 16), (49152, 16, 192, 1), 64), reinterpret_tensor(buf73, (4, 4, 256, 16), (49152, 16, 192, 1), 128), None, False)
            del buf73
            buf75 = buf74[0]
            assert_tensor_metadata(buf75, (4, 4, 256, 16), (16384, 16, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf75, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf74
            assert_size_stride(arg103_1, (64, 64), (64, 1), 'input')
            buf79 = reinterpret_tensor(buf72, (1024, 64), (64, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, x_64, x_65], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf75, (1024, 64), (64, 1), 0), reinterpret_tensor(arg103_1, (64, 64), (1, 64), 0), out=buf79)
            del arg103_1
            assert_size_stride_grouped((arg104_1, arg105_1, arg106_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf83 = reinterpret_tensor(buf75, (4, 256, 64), (16384, 64, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [x_65, x_67, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_16.run(buf68, arg104_1, buf79, arg105_1, arg106_1, buf83, 1024, 64, stream=raw_stream0)
            del arg105_1
            del arg106_1
            assert_size_stride(arg107_1, (128, 64), (64, 1), 'input')
            buf84 = reinterpret_tensor(buf66, (1024, 128), (128, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [x_65, x_67, layer_norm_3, x_68], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf83, (1024, 64), (64, 1), 0), reinterpret_tensor(arg107_1, (64, 128), (1, 64), 0), out=buf84)
            del arg107_1
            assert_size_stride(arg108_1, (128, ), (1, ), 'input')
            buf85 = reinterpret_tensor(buf84, (4, 256, 128), (32768, 128, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [x_68, x_69], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_14.run(buf85, arg108_1, 131072, stream=raw_stream0)
            del arg108_1
            assert_size_stride(arg109_1, (64, 128), (128, 1), 'input')
            buf86 = reinterpret_tensor(buf83, (1024, 64), (64, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [x_68, x_69, x_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf85, (1024, 128), (128, 1), 0), reinterpret_tensor(arg109_1, (128, 64), (1, 128), 0), out=buf86)
            del arg109_1
            del buf85
            assert_size_stride(arg110_1, (64, ), (1, ), 'input')
            buf87 = buf68; del buf68  # reuse
            buf88 = empty_strided_cuda((4, 256, 1), (256, 1, 1024), torch.float32)
            buf89 = empty_strided_cuda((4, 256, 1), (256, 1, 1024), torch.float32)
            # Topologically Sorted Source Nodes: [x_65, x_67, x_71, x_73, x_74], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_17.run(buf87, arg104_1, buf79, arg110_1, buf86, buf88, buf89, 1024, 64, stream=raw_stream0)
            del arg104_1
            del arg110_1
            del buf79
            assert_size_stride_grouped((arg111_1, arg112_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf91 = reinterpret_tensor(buf86, (1024, 2, 16, 2), (64, 32, 2, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75, transpose_4, x_76, transpose_5, x_77], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_18.run(buf87, buf88, buf89, arg111_1, arg112_1, buf91, 4, 16384, stream=raw_stream0)
            del arg111_1
            del arg112_1
            del buf88
            del buf89
            buf92 = reinterpret_tensor(buf87, (1, 64, 32, 32), (65536, 1, 2048, 64), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75, transpose_4, x_76, transpose_5, x_77, x_78], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_19.run(buf91, buf92, 64, 1024, stream=raw_stream0)
            del buf91
            assert_size_stride(arg113_1, (48, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_74, x_75, transpose_4, x_76, transpose_5, x_77, x_78], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            buf93 = extern_kernels.convolution(buf92, arg113_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf93, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            del buf92
            assert_size_stride_grouped((arg114_1, arg115_1, arg116_1, arg117_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf94 = buf93; del buf93  # reuse
            # Topologically Sorted Source Nodes: [x_79], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_10.run(buf94, arg114_1, arg115_1, arg116_1, arg117_1, 49152, stream=raw_stream0)
            del arg114_1
            del arg115_1
            del arg116_1
            del arg117_1
            buf95 = reinterpret_tensor(buf36, (1, 96, 32, 32), (98304, 1, 3072, 96), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [x_80, cat], Original ATen: [aten.silu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_silu_20.run(buf44, buf94, buf95, 98304, stream=raw_stream0)
            del buf44
            del buf94
            assert_size_stride(arg118_1, (48, 96, 3, 3), (864, 9, 3, 1), 'input')
            buf96 = empty_strided_cuda((48, 96, 3, 3), (864, 1, 288, 96), torch.float32)
            # Topologically Sorted Source Nodes: [x_80, cat, x_81], Original ATen: [aten.silu, aten.cat, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_silu_21.run(arg118_1, buf96, 4608, 9, stream=raw_stream0)
            del arg118_1
            # Topologically Sorted Source Nodes: [x_80, cat, x_81], Original ATen: [aten.silu, aten.cat, aten.convolution]
            buf97 = extern_kernels.convolution(buf95, buf96, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf97, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf95
            del buf96
            assert_size_stride_grouped((arg119_1, arg120_1, arg121_1, arg122_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf98 = buf97; del buf97  # reuse
            buf99 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [x_82, x_83], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_9.run(buf99, arg119_1, arg120_1, arg121_1, arg122_1, 49152, stream=raw_stream0)
            del arg119_1
            del arg120_1
            del arg121_1
            del arg122_1
            assert_size_stride(arg123_1, (96, 48, 1, 1), (48, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_83, x_84], Original ATen: [aten.silu, aten.convolution]
            buf100 = extern_kernels.convolution(buf99, arg123_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf100, (1, 96, 32, 32), (98304, 1, 3072, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg123_1
            del buf99
            assert_size_stride_grouped((arg124_1, arg125_1, arg126_1, arg127_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf101 = buf100; del buf100  # reuse
            buf102 = buf101; del buf101  # reuse
            # Topologically Sorted Source Nodes: [x_85, x_86], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_22.run(buf102, arg124_1, arg125_1, arg126_1, arg127_1, 98304, stream=raw_stream0)
            del arg124_1
            del arg125_1
            del arg126_1
            del arg127_1
            assert_size_stride(arg128_1, (96, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_86, x_87], Original ATen: [aten.silu, aten.convolution]
            buf103 = extern_kernels.convolution(buf102, arg128_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf103, (1, 96, 16, 16), (24576, 1, 1536, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg128_1
            del buf102
            assert_size_stride_grouped((arg129_1, arg130_1, arg131_1, arg132_1), ((96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf104 = buf103; del buf103  # reuse
            buf105 = buf104; del buf104  # reuse
            # Topologically Sorted Source Nodes: [x_88, x_89], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_23.run(buf105, arg129_1, arg130_1, arg131_1, arg132_1, 24576, stream=raw_stream0)
            del arg129_1
            del arg130_1
            del arg131_1
            del arg132_1
            assert_size_stride(arg133_1, (64, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_89, x_90], Original ATen: [aten.silu, aten.convolution]
            buf106 = extern_kernels.convolution(buf105, arg133_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf106, (1, 64, 16, 16), (16384, 1, 1024, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg133_1
            del buf105
            assert_size_stride_grouped((arg134_1, arg135_1, arg136_1, arg137_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf107 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_91], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_24.run(buf107, arg134_1, arg135_1, arg136_1, arg137_1, 16384, stream=raw_stream0)
            del arg134_1
            del arg135_1
            del arg136_1
            del arg137_1
            assert_size_stride(arg138_1, (64, 64, 3, 3), (576, 9, 3, 1), 'input')
            buf108 = empty_strided_cuda((64, 64, 3, 3), (576, 1, 192, 64), torch.float32)
            # Topologically Sorted Source Nodes: [x_92], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_25.run(arg138_1, buf108, 4096, 9, stream=raw_stream0)
            del arg138_1
            # Topologically Sorted Source Nodes: [x_92], Original ATen: [aten.convolution]
            buf109 = extern_kernels.convolution(buf107, buf108, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf109, (1, 64, 16, 16), (16384, 1, 1024, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf108
            assert_size_stride_grouped((arg139_1, arg140_1, arg141_1, arg142_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf110 = buf109; del buf109  # reuse
            buf111 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [x_93, x_94], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_26.run(buf111, arg139_1, arg140_1, arg141_1, arg142_1, 16384, stream=raw_stream0)
            del arg139_1
            del arg140_1
            del arg141_1
            del arg142_1
            assert_size_stride(arg143_1, (80, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_94, x_95], Original ATen: [aten.silu, aten.convolution]
            buf112 = extern_kernels.convolution(buf111, arg143_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf112, (1, 80, 16, 16), (20480, 1, 1280, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg143_1
            del buf111
            assert_size_stride_grouped((arg144_1, arg145_1), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf116 = empty_strided_cuda((4, 64, 80), (5120, 80, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, layer_norm_5], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_27.run(buf112, arg144_1, arg145_1, buf116, 256, 80, stream=raw_stream0)
            del arg144_1
            del arg145_1
            assert_size_stride_grouped((arg147_1, arg146_1), ((240, ), (240, 80)), ((1, ), (80, 1)), 'input')
            buf117 = empty_strided_cuda((256, 240), (240, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, layer_norm_5, linear_8], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg147_1, reinterpret_tensor(buf116, (256, 80), (80, 1), 0), reinterpret_tensor(arg146_1, (80, 240), (1, 80), 0), alpha=1, beta=1, out=buf117)
            del arg146_1
            del arg147_1
            # Topologically Sorted Source Nodes: [linear_8, reshape_12, qkv_2, unbind_2, x_98], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf118 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf117, (4, 4, 64, 20), (15360, 20, 240, 1), 0), reinterpret_tensor(buf117, (4, 4, 64, 20), (15360, 20, 240, 1), 80), reinterpret_tensor(buf117, (4, 4, 64, 20), (15360, 20, 240, 1), 160), None, False)
            buf119 = buf118[0]
            assert_tensor_metadata(buf119, (4, 4, 64, 20), (5120, 20, 80, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf119, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf118
            assert_size_stride(arg148_1, (80, 80), (80, 1), 'input')
            buf123 = reinterpret_tensor(buf116, (256, 80), (80, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [transpose_8, x_99, x_100], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf119, (256, 80), (80, 1), 0), reinterpret_tensor(arg148_1, (80, 80), (1, 80), 0), out=buf123)
            del arg148_1
            assert_size_stride_grouped((arg149_1, arg150_1, arg151_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf127 = reinterpret_tensor(buf119, (4, 64, 80), (5120, 80, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, x_100, x_102, layer_norm_6], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_28.run(buf112, arg149_1, buf123, arg150_1, arg151_1, buf127, 256, 80, stream=raw_stream0)
            del arg150_1
            del arg151_1
            assert_size_stride(arg152_1, (160, 80), (80, 1), 'input')
            buf128 = empty_strided_cuda((256, 160), (160, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, x_100, x_102, layer_norm_6, x_103], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf127, (256, 80), (80, 1), 0), reinterpret_tensor(arg152_1, (80, 160), (1, 80), 0), out=buf128)
            del arg152_1
            assert_size_stride(arg153_1, (160, ), (1, ), 'input')
            buf129 = reinterpret_tensor(buf128, (4, 64, 160), (10240, 160, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [x_103, x_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_29.run(buf129, arg153_1, 40960, stream=raw_stream0)
            del arg153_1
            assert_size_stride(arg154_1, (80, 160), (160, 1), 'input')
            buf130 = reinterpret_tensor(buf127, (256, 80), (80, 1), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [x_103, x_104, x_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf129, (256, 160), (160, 1), 0), reinterpret_tensor(arg154_1, (160, 80), (1, 160), 0), out=buf130)
            del arg154_1
            assert_size_stride_grouped((arg155_1, arg156_1, arg157_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf131 = reinterpret_tensor(buf123, (4, 64, 80), (5120, 80, 1), 0); del buf123  # reuse
            buf135 = empty_strided_cuda((4, 64, 80), (5120, 80, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_96, reshape_10, transpose_7, x_97, x_100, x_102, x_106, x_108, layer_norm_7], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_30.run(buf131, buf112, arg149_1, arg155_1, buf130, arg156_1, arg157_1, buf135, 256, 80, stream=raw_stream0)
            del arg149_1
            del arg155_1
            del arg156_1
            del arg157_1
            del buf112
            assert_size_stride_grouped((arg159_1, arg158_1), ((240, ), (240, 80)), ((1, ), (80, 1)), 'input')
            buf136 = buf117; del buf117  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_7, linear_12], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg159_1, reinterpret_tensor(buf135, (256, 80), (80, 1), 0), reinterpret_tensor(arg158_1, (80, 240), (1, 80), 0), alpha=1, beta=1, out=buf136)
            del arg158_1
            del arg159_1
            # Topologically Sorted Source Nodes: [linear_12, reshape_14, qkv_3, unbind_3, x_109], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf137 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf136, (4, 4, 64, 20), (15360, 20, 240, 1), 0), reinterpret_tensor(buf136, (4, 4, 64, 20), (15360, 20, 240, 1), 80), reinterpret_tensor(buf136, (4, 4, 64, 20), (15360, 20, 240, 1), 160), None, False)
            buf138 = buf137[0]
            assert_tensor_metadata(buf138, (4, 4, 64, 20), (5120, 20, 80, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf138, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf137
            assert_size_stride(arg160_1, (80, 80), (80, 1), 'input')
            buf142 = reinterpret_tensor(buf135, (256, 80), (80, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, x_110, x_111], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf138, (256, 80), (80, 1), 0), reinterpret_tensor(arg160_1, (80, 80), (1, 80), 0), out=buf142)
            del arg160_1
            assert_size_stride_grouped((arg161_1, arg162_1, arg163_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf146 = reinterpret_tensor(buf138, (4, 64, 80), (5120, 80, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [x_111, x_113, layer_norm_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31.run(buf131, arg161_1, buf142, arg162_1, arg163_1, buf146, 256, 80, stream=raw_stream0)
            del arg162_1
            del arg163_1
            assert_size_stride(arg164_1, (160, 80), (80, 1), 'input')
            buf147 = reinterpret_tensor(buf129, (256, 160), (160, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [x_111, x_113, layer_norm_8, x_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf146, (256, 80), (80, 1), 0), reinterpret_tensor(arg164_1, (80, 160), (1, 80), 0), out=buf147)
            del arg164_1
            assert_size_stride(arg165_1, (160, ), (1, ), 'input')
            buf148 = reinterpret_tensor(buf147, (4, 64, 160), (10240, 160, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [x_114, x_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_29.run(buf148, arg165_1, 40960, stream=raw_stream0)
            del arg165_1
            assert_size_stride(arg166_1, (80, 160), (160, 1), 'input')
            buf149 = reinterpret_tensor(buf146, (256, 80), (80, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [x_114, x_115, x_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf148, (256, 160), (160, 1), 0), reinterpret_tensor(arg166_1, (160, 80), (1, 160), 0), out=buf149)
            del arg166_1
            assert_size_stride_grouped((arg167_1, arg168_1, arg169_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf150 = buf131; del buf131  # reuse
            buf154 = reinterpret_tensor(buf130, (4, 64, 80), (5120, 80, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [x_111, x_113, x_117, x_119, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32.run(buf150, arg161_1, buf142, arg167_1, buf149, arg168_1, arg169_1, buf154, 256, 80, stream=raw_stream0)
            del arg161_1
            del arg167_1
            del arg168_1
            del arg169_1
            del buf142
            assert_size_stride_grouped((arg171_1, arg170_1), ((240, ), (240, 80)), ((1, ), (80, 1)), 'input')
            buf155 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_9, linear_16], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg171_1, reinterpret_tensor(buf154, (256, 80), (80, 1), 0), reinterpret_tensor(arg170_1, (80, 240), (1, 80), 0), alpha=1, beta=1, out=buf155)
            del arg170_1
            del arg171_1
            # Topologically Sorted Source Nodes: [linear_16, reshape_16, qkv_4, unbind_4, x_120], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf156 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf155, (4, 4, 64, 20), (15360, 20, 240, 1), 0), reinterpret_tensor(buf155, (4, 4, 64, 20), (15360, 20, 240, 1), 80), reinterpret_tensor(buf155, (4, 4, 64, 20), (15360, 20, 240, 1), 160), None, False)
            buf157 = buf156[0]
            assert_tensor_metadata(buf157, (4, 4, 64, 20), (5120, 20, 80, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf157, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf156
            assert_size_stride(arg172_1, (80, 80), (80, 1), 'input')
            buf161 = reinterpret_tensor(buf154, (256, 80), (80, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [transpose_10, x_121, x_122], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf157, (256, 80), (80, 1), 0), reinterpret_tensor(arg172_1, (80, 80), (1, 80), 0), out=buf161)
            del arg172_1
            assert_size_stride_grouped((arg173_1, arg174_1, arg175_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf165 = reinterpret_tensor(buf157, (4, 64, 80), (5120, 80, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_124, layer_norm_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31.run(buf150, arg173_1, buf161, arg174_1, arg175_1, buf165, 256, 80, stream=raw_stream0)
            del arg174_1
            del arg175_1
            assert_size_stride(arg176_1, (160, 80), (80, 1), 'input')
            buf166 = reinterpret_tensor(buf148, (256, 160), (160, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_124, layer_norm_10, x_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf165, (256, 80), (80, 1), 0), reinterpret_tensor(arg176_1, (80, 160), (1, 80), 0), out=buf166)
            del arg176_1
            assert_size_stride(arg177_1, (160, ), (1, ), 'input')
            buf167 = reinterpret_tensor(buf166, (4, 64, 160), (10240, 160, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [x_125, x_126], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_29.run(buf167, arg177_1, 40960, stream=raw_stream0)
            del arg177_1
            assert_size_stride(arg178_1, (80, 160), (160, 1), 'input')
            buf168 = reinterpret_tensor(buf165, (256, 80), (80, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [x_125, x_126, x_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf167, (256, 160), (160, 1), 0), reinterpret_tensor(arg178_1, (160, 80), (1, 160), 0), out=buf168)
            del arg178_1
            assert_size_stride_grouped((arg179_1, arg180_1, arg181_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf169 = buf150; del buf150  # reuse
            buf173 = reinterpret_tensor(buf149, (4, 64, 80), (5120, 80, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [x_122, x_124, x_128, x_130, layer_norm_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_32.run(buf169, arg173_1, buf161, arg179_1, buf168, arg180_1, arg181_1, buf173, 256, 80, stream=raw_stream0)
            del arg173_1
            del arg179_1
            del arg180_1
            del arg181_1
            del buf161
            del buf168
            assert_size_stride_grouped((arg183_1, arg182_1), ((240, ), (240, 80)), ((1, ), (80, 1)), 'input')
            buf174 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_11, linear_20], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg183_1, reinterpret_tensor(buf173, (256, 80), (80, 1), 0), reinterpret_tensor(arg182_1, (80, 240), (1, 80), 0), alpha=1, beta=1, out=buf174)
            del arg182_1
            del arg183_1
            # Topologically Sorted Source Nodes: [linear_20, reshape_18, qkv_5, unbind_5, x_131], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf175 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf174, (4, 4, 64, 20), (15360, 20, 240, 1), 0), reinterpret_tensor(buf174, (4, 4, 64, 20), (15360, 20, 240, 1), 80), reinterpret_tensor(buf174, (4, 4, 64, 20), (15360, 20, 240, 1), 160), None, False)
            del buf174
            buf176 = buf175[0]
            assert_tensor_metadata(buf176, (4, 4, 64, 20), (5120, 20, 80, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf176, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf175
            assert_size_stride(arg184_1, (80, 80), (80, 1), 'input')
            buf180 = reinterpret_tensor(buf173, (256, 80), (80, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, x_132, x_133], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf176, (256, 80), (80, 1), 0), reinterpret_tensor(arg184_1, (80, 80), (1, 80), 0), out=buf180)
            del arg184_1
            assert_size_stride_grouped((arg185_1, arg186_1, arg187_1), ((80, ), (80, ), (80, )), ((1, ), (1, ), (1, )), 'input')
            buf184 = reinterpret_tensor(buf176, (4, 64, 80), (5120, 80, 1), 0); del buf176  # reuse
            # Topologically Sorted Source Nodes: [x_133, x_135, layer_norm_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_31.run(buf169, arg185_1, buf180, arg186_1, arg187_1, buf184, 256, 80, stream=raw_stream0)
            del arg186_1
            del arg187_1
            assert_size_stride(arg188_1, (160, 80), (80, 1), 'input')
            buf185 = reinterpret_tensor(buf167, (256, 160), (160, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [x_133, x_135, layer_norm_12, x_136], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf184, (256, 80), (80, 1), 0), reinterpret_tensor(arg188_1, (80, 160), (1, 80), 0), out=buf185)
            del arg188_1
            assert_size_stride(arg189_1, (160, ), (1, ), 'input')
            buf186 = reinterpret_tensor(buf185, (4, 64, 160), (10240, 160, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [x_136, x_137], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_29.run(buf186, arg189_1, 40960, stream=raw_stream0)
            del arg189_1
            assert_size_stride(arg190_1, (80, 160), (160, 1), 'input')
            buf187 = reinterpret_tensor(buf184, (256, 80), (80, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [x_136, x_137, x_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf186, (256, 160), (160, 1), 0), reinterpret_tensor(arg190_1, (160, 80), (1, 160), 0), out=buf187)
            del arg190_1
            del buf186
            assert_size_stride(arg191_1, (80, ), (1, ), 'input')
            buf188 = buf169; del buf169  # reuse
            buf189 = empty_strided_cuda((4, 64, 1), (64, 1, 256), torch.float32)
            buf190 = empty_strided_cuda((4, 64, 1), (64, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [x_133, x_135, x_139, x_141, x_142], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_33.run(buf188, arg185_1, buf180, arg191_1, buf187, buf189, buf190, 256, 80, stream=raw_stream0)
            del arg185_1
            del arg191_1
            del buf180
            assert_size_stride_grouped((arg192_1, arg193_1), ((80, ), (80, )), ((1, ), (1, )), 'input')
            buf192 = reinterpret_tensor(buf187, (640, 2, 8, 2), (32, 16, 2, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [x_142, x_143, transpose_12, x_144, transpose_13, x_145], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_34.run(buf188, buf189, buf190, arg192_1, arg193_1, buf192, 4, 5120, stream=raw_stream0)
            del arg192_1
            del arg193_1
            del buf189
            del buf190
            buf193 = reinterpret_tensor(buf188, (1, 80, 16, 16), (20480, 1, 1280, 80), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [x_142, x_143, transpose_12, x_144, transpose_13, x_145, x_146], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_35.run(buf192, buf193, 80, 256, stream=raw_stream0)
            del buf192
            assert_size_stride(arg194_1, (64, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_142, x_143, transpose_12, x_144, transpose_13, x_145, x_146], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            buf194 = extern_kernels.convolution(buf193, arg194_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf194, (1, 64, 16, 16), (16384, 1, 1024, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg194_1
            del buf193
            assert_size_stride_grouped((arg195_1, arg196_1, arg197_1, arg198_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf195 = buf194; del buf194  # reuse
            # Topologically Sorted Source Nodes: [x_147], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_24.run(buf195, arg195_1, arg196_1, arg197_1, arg198_1, 16384, stream=raw_stream0)
            del arg195_1
            del arg196_1
            del arg197_1
            del arg198_1
            buf196 = empty_strided_cuda((1, 128, 16, 16), (32768, 1, 2048, 128), torch.float32)
            # Topologically Sorted Source Nodes: [x_148, cat_1], Original ATen: [aten.silu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_silu_36.run(buf107, buf195, buf196, 32768, stream=raw_stream0)
            del buf107
            del buf195
            assert_size_stride(arg199_1, (64, 128, 3, 3), (1152, 9, 3, 1), 'input')
            buf197 = empty_strided_cuda((64, 128, 3, 3), (1152, 1, 384, 128), torch.float32)
            # Topologically Sorted Source Nodes: [x_148, cat_1, x_149], Original ATen: [aten.silu, aten.cat, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_silu_37.run(arg199_1, buf197, 8192, 9, stream=raw_stream0)
            del arg199_1
            # Topologically Sorted Source Nodes: [x_148, cat_1, x_149], Original ATen: [aten.silu, aten.cat, aten.convolution]
            buf198 = extern_kernels.convolution(buf196, buf197, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf198, (1, 64, 16, 16), (16384, 1, 1024, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf196
            del buf197
            assert_size_stride_grouped((arg200_1, arg201_1, arg202_1, arg203_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf199 = buf198; del buf198  # reuse
            buf200 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [x_150, x_151], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_26.run(buf200, arg200_1, arg201_1, arg202_1, arg203_1, 16384, stream=raw_stream0)
            del arg200_1
            del arg201_1
            del arg202_1
            del arg203_1
            assert_size_stride(arg204_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_151, x_152], Original ATen: [aten.silu, aten.convolution]
            buf201 = extern_kernels.convolution(buf200, arg204_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf201, (1, 128, 16, 16), (32768, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg204_1
            del buf200
            assert_size_stride_grouped((arg205_1, arg206_1, arg207_1, arg208_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf202 = buf201; del buf201  # reuse
            buf203 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [x_153, x_154], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_38.run(buf203, arg205_1, arg206_1, arg207_1, arg208_1, 32768, stream=raw_stream0)
            del arg205_1
            del arg206_1
            del arg207_1
            del arg208_1
            assert_size_stride(arg209_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_154, x_155], Original ATen: [aten.silu, aten.convolution]
            buf204 = extern_kernels.convolution(buf203, arg209_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf204, (1, 128, 8, 8), (8192, 1, 1024, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg209_1
            del buf203
            assert_size_stride_grouped((arg210_1, arg211_1, arg212_1, arg213_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf205 = buf204; del buf204  # reuse
            buf206 = buf205; del buf205  # reuse
            # Topologically Sorted Source Nodes: [x_156, x_157], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_39.run(buf206, arg210_1, arg211_1, arg212_1, arg213_1, 8192, stream=raw_stream0)
            del arg210_1
            del arg211_1
            del arg212_1
            del arg213_1
            assert_size_stride(arg214_1, (80, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_157, x_158], Original ATen: [aten.silu, aten.convolution]
            buf207 = extern_kernels.convolution(buf206, arg214_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf207, (1, 80, 8, 8), (5120, 1, 640, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg214_1
            del buf206
            assert_size_stride_grouped((arg215_1, arg216_1, arg217_1, arg218_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf208 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [x_159], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_40.run(buf208, arg215_1, arg216_1, arg217_1, arg218_1, 5120, stream=raw_stream0)
            del arg215_1
            del arg216_1
            del arg217_1
            del arg218_1
            assert_size_stride(arg219_1, (80, 80, 3, 3), (720, 9, 3, 1), 'input')
            buf209 = empty_strided_cuda((80, 80, 3, 3), (720, 1, 240, 80), torch.float32)
            # Topologically Sorted Source Nodes: [x_160], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_41.run(arg219_1, buf209, 6400, 9, stream=raw_stream0)
            del arg219_1
            # Topologically Sorted Source Nodes: [x_160], Original ATen: [aten.convolution]
            buf210 = extern_kernels.convolution(buf208, buf209, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf210, (1, 80, 8, 8), (5120, 1, 640, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del buf209
            assert_size_stride_grouped((arg220_1, arg221_1, arg222_1, arg223_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf211 = buf210; del buf210  # reuse
            buf212 = buf211; del buf211  # reuse
            # Topologically Sorted Source Nodes: [x_161, x_162], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_42.run(buf212, arg220_1, arg221_1, arg222_1, arg223_1, 5120, stream=raw_stream0)
            del arg220_1
            del arg221_1
            del arg222_1
            del arg223_1
            assert_size_stride(arg224_1, (96, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_162, x_163], Original ATen: [aten.silu, aten.convolution]
            buf213 = extern_kernels.convolution(buf212, arg224_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf213, (1, 96, 8, 8), (6144, 1, 768, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg224_1
            del buf212
            assert_size_stride_grouped((arg225_1, arg226_1), ((96, ), (96, )), ((1, ), (1, )), 'input')
            buf217 = empty_strided_cuda((4, 16, 96), (1536, 96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, layer_norm_14], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_layer_norm_transpose_view_43.run(buf213, arg225_1, arg226_1, buf217, 64, 96, stream=raw_stream0)
            del arg225_1
            del arg226_1
            assert_size_stride_grouped((arg228_1, arg227_1), ((288, ), (288, 96)), ((1, ), (96, 1)), 'input')
            buf218 = empty_strided_cuda((64, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, layer_norm_14, linear_24], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg228_1, reinterpret_tensor(buf217, (64, 96), (96, 1), 0), reinterpret_tensor(arg227_1, (96, 288), (1, 96), 0), alpha=1, beta=1, out=buf218)
            del arg227_1
            del arg228_1
            # Topologically Sorted Source Nodes: [linear_24, reshape_25, qkv_6, unbind_6, x_166], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf219 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf218, (4, 4, 16, 24), (4608, 24, 288, 1), 0), reinterpret_tensor(buf218, (4, 4, 16, 24), (4608, 24, 288, 1), 96), reinterpret_tensor(buf218, (4, 4, 16, 24), (4608, 24, 288, 1), 192), None, False)
            buf220 = buf219[0]
            assert_tensor_metadata(buf220, (4, 4, 16, 24), (1536, 24, 96, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf220, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf219
            assert_size_stride(arg229_1, (96, 96), (96, 1), 'input')
            buf224 = reinterpret_tensor(buf217, (64, 96), (96, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [transpose_16, x_167, x_168], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf220, (64, 96), (96, 1), 0), reinterpret_tensor(arg229_1, (96, 96), (1, 96), 0), out=buf224)
            del arg229_1
            assert_size_stride_grouped((arg230_1, arg231_1, arg232_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf228 = reinterpret_tensor(buf220, (4, 16, 96), (1536, 96, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, x_168, x_170, layer_norm_15], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_44.run(buf213, arg230_1, buf224, arg231_1, arg232_1, buf228, 64, 96, stream=raw_stream0)
            del arg231_1
            del arg232_1
            assert_size_stride(arg233_1, (192, 96), (96, 1), 'input')
            buf229 = empty_strided_cuda((64, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, x_168, x_170, layer_norm_15, x_171], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf228, (64, 96), (96, 1), 0), reinterpret_tensor(arg233_1, (96, 192), (1, 96), 0), out=buf229)
            del arg233_1
            assert_size_stride(arg234_1, (192, ), (1, ), 'input')
            buf230 = reinterpret_tensor(buf229, (4, 16, 192), (3072, 192, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [x_171, x_172], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_45.run(buf230, arg234_1, 12288, stream=raw_stream0)
            del arg234_1
            assert_size_stride(arg235_1, (96, 192), (192, 1), 'input')
            buf231 = reinterpret_tensor(buf228, (64, 96), (96, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [x_171, x_172, x_174], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf230, (64, 192), (192, 1), 0), reinterpret_tensor(arg235_1, (192, 96), (1, 192), 0), out=buf231)
            del arg235_1
            assert_size_stride_grouped((arg236_1, arg237_1, arg238_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf232 = reinterpret_tensor(buf224, (4, 16, 96), (1536, 96, 1), 0); del buf224  # reuse
            buf236 = empty_strided_cuda((4, 16, 96), (1536, 96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_22, x_164, reshape_23, transpose_15, x_165, x_168, x_170, x_174, x_176, layer_norm_16], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_transpose_view_46.run(buf232, buf213, arg230_1, arg236_1, buf231, arg237_1, arg238_1, buf236, 64, 96, stream=raw_stream0)
            del arg230_1
            del arg236_1
            del arg237_1
            del arg238_1
            del buf213
            assert_size_stride_grouped((arg240_1, arg239_1), ((288, ), (288, 96)), ((1, ), (96, 1)), 'input')
            buf237 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_16, linear_28], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg240_1, reinterpret_tensor(buf236, (64, 96), (96, 1), 0), reinterpret_tensor(arg239_1, (96, 288), (1, 96), 0), alpha=1, beta=1, out=buf237)
            del arg239_1
            del arg240_1
            # Topologically Sorted Source Nodes: [linear_28, reshape_27, qkv_7, unbind_7, x_177], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf238 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf237, (4, 4, 16, 24), (4608, 24, 288, 1), 0), reinterpret_tensor(buf237, (4, 4, 16, 24), (4608, 24, 288, 1), 96), reinterpret_tensor(buf237, (4, 4, 16, 24), (4608, 24, 288, 1), 192), None, False)
            buf239 = buf238[0]
            assert_tensor_metadata(buf239, (4, 4, 16, 24), (1536, 24, 96, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf239, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf238
            assert_size_stride(arg241_1, (96, 96), (96, 1), 'input')
            buf243 = reinterpret_tensor(buf236, (64, 96), (96, 1), 0); del buf236  # reuse
            # Topologically Sorted Source Nodes: [transpose_17, x_178, x_179], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf239, (64, 96), (96, 1), 0), reinterpret_tensor(arg241_1, (96, 96), (1, 96), 0), out=buf243)
            del arg241_1
            assert_size_stride_grouped((arg242_1, arg243_1, arg244_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf247 = reinterpret_tensor(buf239, (4, 16, 96), (1536, 96, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [x_179, x_181, layer_norm_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47.run(buf232, arg242_1, buf243, arg243_1, arg244_1, buf247, 64, 96, stream=raw_stream0)
            del arg243_1
            del arg244_1
            assert_size_stride(arg245_1, (192, 96), (96, 1), 'input')
            buf248 = reinterpret_tensor(buf230, (64, 192), (192, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [x_179, x_181, layer_norm_17, x_182], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf247, (64, 96), (96, 1), 0), reinterpret_tensor(arg245_1, (96, 192), (1, 96), 0), out=buf248)
            del arg245_1
            assert_size_stride(arg246_1, (192, ), (1, ), 'input')
            buf249 = reinterpret_tensor(buf248, (4, 16, 192), (3072, 192, 1), 0); del buf248  # reuse
            # Topologically Sorted Source Nodes: [x_182, x_183], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_45.run(buf249, arg246_1, 12288, stream=raw_stream0)
            del arg246_1
            assert_size_stride(arg247_1, (96, 192), (192, 1), 'input')
            buf250 = reinterpret_tensor(buf247, (64, 96), (96, 1), 0); del buf247  # reuse
            # Topologically Sorted Source Nodes: [x_182, x_183, x_185], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf249, (64, 192), (192, 1), 0), reinterpret_tensor(arg247_1, (192, 96), (1, 192), 0), out=buf250)
            del arg247_1
            assert_size_stride_grouped((arg248_1, arg249_1, arg250_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf251 = buf232; del buf232  # reuse
            buf255 = reinterpret_tensor(buf231, (4, 16, 96), (1536, 96, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [x_179, x_181, x_185, x_187, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_48.run(buf251, arg242_1, buf243, arg248_1, buf250, arg249_1, arg250_1, buf255, 64, 96, stream=raw_stream0)
            del arg242_1
            del arg248_1
            del arg249_1
            del arg250_1
            del buf243
            del buf250
            assert_size_stride_grouped((arg252_1, arg251_1), ((288, ), (288, 96)), ((1, ), (96, 1)), 'input')
            buf256 = buf237; del buf237  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_18, linear_32], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg252_1, reinterpret_tensor(buf255, (64, 96), (96, 1), 0), reinterpret_tensor(arg251_1, (96, 288), (1, 96), 0), alpha=1, beta=1, out=buf256)
            del arg251_1
            del arg252_1
            # Topologically Sorted Source Nodes: [linear_32, reshape_29, qkv_8, unbind_8, x_188], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf257 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf256, (4, 4, 16, 24), (4608, 24, 288, 1), 0), reinterpret_tensor(buf256, (4, 4, 16, 24), (4608, 24, 288, 1), 96), reinterpret_tensor(buf256, (4, 4, 16, 24), (4608, 24, 288, 1), 192), None, False)
            del buf256
            buf258 = buf257[0]
            assert_tensor_metadata(buf258, (4, 4, 16, 24), (1536, 24, 96, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf258, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf257
            assert_size_stride(arg253_1, (96, 96), (96, 1), 'input')
            buf262 = reinterpret_tensor(buf255, (64, 96), (96, 1), 0); del buf255  # reuse
            # Topologically Sorted Source Nodes: [transpose_18, x_189, x_190], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf258, (64, 96), (96, 1), 0), reinterpret_tensor(arg253_1, (96, 96), (1, 96), 0), out=buf262)
            del arg253_1
            assert_size_stride_grouped((arg254_1, arg255_1, arg256_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf266 = reinterpret_tensor(buf258, (4, 16, 96), (1536, 96, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [x_190, x_192, layer_norm_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_47.run(buf251, arg254_1, buf262, arg255_1, arg256_1, buf266, 64, 96, stream=raw_stream0)
            del arg255_1
            del arg256_1
            assert_size_stride(arg257_1, (192, 96), (96, 1), 'input')
            buf267 = reinterpret_tensor(buf249, (64, 192), (192, 1), 0); del buf249  # reuse
            # Topologically Sorted Source Nodes: [x_190, x_192, layer_norm_19, x_193], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf266, (64, 96), (96, 1), 0), reinterpret_tensor(arg257_1, (96, 192), (1, 96), 0), out=buf267)
            del arg257_1
            assert_size_stride(arg258_1, (192, ), (1, ), 'input')
            buf268 = reinterpret_tensor(buf267, (4, 16, 192), (3072, 192, 1), 0); del buf267  # reuse
            # Topologically Sorted Source Nodes: [x_193, x_194], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_silu_45.run(buf268, arg258_1, 12288, stream=raw_stream0)
            del arg258_1
            assert_size_stride(arg259_1, (96, 192), (192, 1), 'input')
            buf269 = reinterpret_tensor(buf266, (64, 96), (96, 1), 0); del buf266  # reuse
            # Topologically Sorted Source Nodes: [x_193, x_194, x_196], Original ATen: [aten.addmm, aten._unsafe_view, aten.silu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf268, (64, 192), (192, 1), 0), reinterpret_tensor(arg259_1, (192, 96), (1, 192), 0), out=buf269)
            del arg259_1
            del buf268
            assert_size_stride(arg260_1, (96, ), (1, ), 'input')
            buf270 = buf251; del buf251  # reuse
            buf271 = empty_strided_cuda((4, 16, 1), (16, 1, 64), torch.float32)
            buf272 = empty_strided_cuda((4, 16, 1), (16, 1, 64), torch.float32)
            # Topologically Sorted Source Nodes: [x_190, x_192, x_196, x_198, x_199], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_49.run(buf270, arg254_1, buf262, arg260_1, buf269, buf271, buf272, 64, 96, stream=raw_stream0)
            del arg254_1
            del arg260_1
            del buf262
            assert_size_stride_grouped((arg261_1, arg262_1), ((96, ), (96, )), ((1, ), (1, )), 'input')
            buf274 = reinterpret_tensor(buf269, (384, 2, 4, 2), (16, 8, 2, 1), 0); del buf269  # reuse
            # Topologically Sorted Source Nodes: [x_199, x_200, transpose_19, x_201, transpose_20, x_202], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_native_layer_norm_transpose_view_50.run(buf270, buf271, buf272, arg261_1, arg262_1, buf274, 4, 1536, stream=raw_stream0)
            del arg261_1
            del arg262_1
            del buf271
            del buf272
            buf275 = reinterpret_tensor(buf270, (1, 96, 8, 8), (6144, 1, 768, 96), 0); del buf270  # reuse
            # Topologically Sorted Source Nodes: [x_199, x_200, transpose_19, x_201, transpose_20, x_202, x_203], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_layer_norm_transpose_view_51.run(buf274, buf275, 96, 64, stream=raw_stream0)
            del buf274
            assert_size_stride(arg263_1, (80, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_199, x_200, transpose_19, x_201, transpose_20, x_202, x_203], Original ATen: [aten.native_layer_norm, aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.convolution]
            buf276 = extern_kernels.convolution(buf275, arg263_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf276, (1, 80, 8, 8), (5120, 1, 640, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del arg263_1
            del buf275
            assert_size_stride_grouped((arg264_1, arg265_1, arg266_1, arg267_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf277 = buf276; del buf276  # reuse
            # Topologically Sorted Source Nodes: [x_204], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_40.run(buf277, arg264_1, arg265_1, arg266_1, arg267_1, 5120, stream=raw_stream0)
            del arg264_1
            del arg265_1
            del arg266_1
            del arg267_1
            buf278 = empty_strided_cuda((1, 160, 8, 8), (10240, 1, 1280, 160), torch.float32)
            # Topologically Sorted Source Nodes: [x_205, cat_2], Original ATen: [aten.silu, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_silu_52.run(buf208, buf277, buf278, 10240, stream=raw_stream0)
            del buf208
            del buf277
            assert_size_stride(arg268_1, (80, 160, 3, 3), (1440, 9, 3, 1), 'input')
            buf279 = empty_strided_cuda((80, 160, 3, 3), (1440, 1, 480, 160), torch.float32)
            # Topologically Sorted Source Nodes: [x_205, cat_2, x_206], Original ATen: [aten.silu, aten.cat, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_convolution_silu_53.run(arg268_1, buf279, 12800, 9, stream=raw_stream0)
            del arg268_1
            # Topologically Sorted Source Nodes: [x_205, cat_2, x_206], Original ATen: [aten.silu, aten.cat, aten.convolution]
            buf280 = extern_kernels.convolution(buf278, buf279, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf280, (1, 80, 8, 8), (5120, 1, 640, 80), torch.float32, 'torch.ops.aten.convolution.default')
            del buf278
            del buf279
            assert_size_stride_grouped((arg269_1, arg270_1, arg271_1, arg272_1), ((80, ), (80, ), (80, ), (80, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf281 = buf280; del buf280  # reuse
            buf282 = buf281; del buf281  # reuse
            # Topologically Sorted Source Nodes: [x_207, x_208], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_42.run(buf282, arg269_1, arg270_1, arg271_1, arg272_1, 5120, stream=raw_stream0)
            del arg269_1
            del arg270_1
            del arg271_1
            del arg272_1
            assert_size_stride(arg273_1, (320, 80, 1, 1), (80, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_208, x_209], Original ATen: [aten.silu, aten.convolution]
            buf283 = extern_kernels.convolution(buf282, arg273_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf283, (1, 320, 8, 8), (20480, 1, 2560, 320), torch.float32, 'torch.ops.aten.convolution.default')
            del arg273_1
            del buf282
            assert_size_stride_grouped((arg274_1, arg275_1, arg276_1, arg277_1), ((320, ), (320, ), (320, ), (320, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf284 = buf283; del buf283  # reuse
            buf285 = empty_strided_cuda((1, 320, 1, 1), (320, 1, 320, 320), torch.float32)
            buf286 = buf285; del buf285  # reuse
            # Topologically Sorted Source Nodes: [x_210, x_211, x_212], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_silu_54.run(buf284, buf286, arg274_1, arg275_1, arg276_1, arg277_1, 320, 64, stream=raw_stream0)
            del arg274_1
            del arg275_1
            del arg276_1
            del arg277_1
            del buf284
            assert_size_stride_grouped((arg279_1, arg278_1), ((1000, ), (1000, 320)), ((1, ), (320, 1)), 'input')
            buf287 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_211, x_212, x_213, x_215], Original ATen: [aten.silu, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg279_1, reinterpret_tensor(buf286, (1, 320), (0, 1), 0), reinterpret_tensor(arg278_1, (320, 1000), (1, 320), 0), alpha=1, beta=1, out=buf287)
            del arg278_1
            del arg279_1
            del buf286
        return (buf287, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((16, 3, 3, 3), (27, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((1, 3, 256, 256), (196608, 65536, 256, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((32, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((32, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((16, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((16, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((32, 16, 1, 1), (16, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((32, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((24, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((48, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((48, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((24, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((48, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((48, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((24, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((48, 24, 1, 1), (24, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((48, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((48, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((48, 48, 3, 3), (432, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((64, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((192, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((64, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((192, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((64, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((48, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((48, 96, 3, 3), (864, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((96, 48, 1, 1), (48, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((96, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((64, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((64, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((80, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((240, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((80, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((160, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((80, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((240, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((80, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((160, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((80, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((240, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((80, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((160, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((80, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((240, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((240, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((80, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((160, 80), (80, 1), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((80, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((64, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((64, 128, 3, 3), (1152, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((80, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((80, 80, 3, 3), (720, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((96, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((288, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((96, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((192, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((96, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((288, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((96, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg245_1 = rand_strided((192, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg246_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg247_1 = rand_strided((96, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg248_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg249_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg250_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg251_1 = rand_strided((288, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg252_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg253_1 = rand_strided((96, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg254_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg255_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg256_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg257_1 = rand_strided((192, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg258_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg259_1 = rand_strided((96, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg260_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg261_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg262_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg263_1 = rand_strided((80, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg264_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg265_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg266_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg267_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg268_1 = rand_strided((80, 160, 3, 3), (1440, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg269_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg270_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg271_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg272_1 = rand_strided((80, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg273_1 = rand_strided((320, 80, 1, 1), (80, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg274_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg275_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg276_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg277_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg278_1 = rand_strided((1000, 320), (320, 1), device='cuda:0', dtype=torch.float32)
    arg279_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1, arg245_1, arg246_1, arg247_1, arg248_1, arg249_1, arg250_1, arg251_1, arg252_1, arg253_1, arg254_1, arg255_1, arg256_1, arg257_1, arg258_1, arg259_1, arg260_1, arg261_1, arg262_1, arg263_1, arg264_1, arg265_1, arg266_1, arg267_1, arg268_1, arg269_1, arg270_1, arg271_1, arg272_1, arg273_1, arg274_1, arg275_1, arg276_1, arg277_1, arg278_1, arg279_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

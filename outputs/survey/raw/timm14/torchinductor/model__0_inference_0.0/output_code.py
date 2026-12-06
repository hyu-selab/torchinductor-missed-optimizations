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
#   %div : Tensor "f32[1, 16, 128, 128][262144, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_1, %add_2), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/ta/ctagwavx4rme47qmmhybks2stk4kajcpkruhnwsfvbqws2iog7hv.py
# Topologically Sorted Source Nodes: [x_10], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_10 => add_10, add_9, mul_6, mul_7, rsqrt_3, sub_3, unsqueeze_24, unsqueeze_25, unsqueeze_26, unsqueeze_27, unsqueeze_28, unsqueeze_29, unsqueeze_30, unsqueeze_31
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 32, 128, 128][524288, 1, 4096, 32]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg17_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %arg19_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %unsqueeze_24 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg17_1, -1), kwargs = {})
#   %unsqueeze_25 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_24, -1), kwargs = {})
#   %sub_3 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_3, %unsqueeze_25), kwargs = {})
#   %add_9 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_9,), kwargs = {})
#   %unsqueeze_26 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_3, -1), kwargs = {})
#   %unsqueeze_27 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_26, -1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %unsqueeze_27), kwargs = {})
#   %unsqueeze_28 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg19_1, -1), kwargs = {})
#   %unsqueeze_29 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_28, -1), kwargs = {})
#   %mul_7 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %unsqueeze_29), kwargs = {})
#   %unsqueeze_30 : Tensor "f32[32, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg20_1, -1), kwargs = {})
#   %unsqueeze_31 : Tensor "f32[32, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_30, -1), kwargs = {})
#   %add_10 : Tensor "f32[1, 32, 128, 128][524288, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %unsqueeze_31), kwargs = {})
#   return %add_10
triton_poi_fused__native_batch_norm_legit_no_training_4 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6291968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pq/cpqyzw6ajzayhvrvh5johm5fpkmzemscph4tt5o7ap3vhdadalhh.py
# Topologically Sorted Source Nodes: [x_12, x_13], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_12 => add_11, add_12, mul_8, mul_9, rsqrt_4, sub_4, unsqueeze_32, unsqueeze_33, unsqueeze_34, unsqueeze_35, unsqueeze_36, unsqueeze_37, unsqueeze_38, unsqueeze_39
#   x_13 => add_13, div_3, exp_3, neg_3
# Graph fragment:
#   %convolution_4 : Tensor "f32[1, 64, 128, 128][1048576, 1, 8192, 64]cuda:0" = PlaceHolder[target=convolution_4]
#   %arg22_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg23_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %arg25_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %add_12 : Tensor "f32[1, 64, 128, 128][1048576, 1, 8192, 64]cuda:0" = PlaceHolder[target=add_12]
#   %unsqueeze_32 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg22_1, -1), kwargs = {})
#   %unsqueeze_33 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_32, -1), kwargs = {})
#   %sub_4 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_4, %unsqueeze_33), kwargs = {})
#   %add_11 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg23_1, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %unsqueeze_34 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_4, -1), kwargs = {})
#   %unsqueeze_35 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_34, -1), kwargs = {})
#   %mul_8 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %unsqueeze_35), kwargs = {})
#   %unsqueeze_36 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg24_1, -1), kwargs = {})
#   %unsqueeze_37 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_36, -1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %unsqueeze_37), kwargs = {})
#   %unsqueeze_38 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg25_1, -1), kwargs = {})
#   %unsqueeze_39 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_38, -1), kwargs = {})
#   %add_12 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %unsqueeze_39), kwargs = {})
#   %neg_3 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_12,), kwargs = {})
#   %exp_3 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_3,), kwargs = {})
#   %add_13 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_3, 1), kwargs = {})
#   %div_3 : Tensor "f32[1, 64, 128, 128][1048576, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_12, %add_13), kwargs = {})
#   return %add_12,%div_3
triton_poi_fused__native_batch_norm_legit_no_training_silu_5 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 12583936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1048576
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


# kernel path: /workspace/work/survey/cache/5c/c5ch7eimq6cp4zzi52lgmddf7i5bg2fntw7hyabguyrqloyftjjw.py
# Topologically Sorted Source Nodes: [x_15, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_15 => add_14, add_15, mul_10, mul_11, rsqrt_5, sub_5, unsqueeze_40, unsqueeze_41, unsqueeze_42, unsqueeze_43, unsqueeze_44, unsqueeze_45, unsqueeze_46, unsqueeze_47
#   x_16 => add_16, div_4, exp_4, neg_4
# Graph fragment:
#   %convolution_5 : Tensor "f32[1, 64, 64, 64][262144, 1, 4096, 64]cuda:0" = PlaceHolder[target=convolution_5]
#   %arg27_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %arg29_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %add_15 : Tensor "f32[1, 64, 64, 64][262144, 1, 4096, 64]cuda:0" = PlaceHolder[target=add_15]
#   %unsqueeze_40 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg27_1, -1), kwargs = {})
#   %unsqueeze_41 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_40, -1), kwargs = {})
#   %sub_5 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_5, %unsqueeze_41), kwargs = {})
#   %add_14 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %unsqueeze_42 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_5, -1), kwargs = {})
#   %unsqueeze_43 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_42, -1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %unsqueeze_43), kwargs = {})
#   %unsqueeze_44 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg29_1, -1), kwargs = {})
#   %unsqueeze_45 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_44, -1), kwargs = {})
#   %mul_11 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %unsqueeze_45), kwargs = {})
#   %unsqueeze_46 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg30_1, -1), kwargs = {})
#   %unsqueeze_47 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_46, -1), kwargs = {})
#   %add_15 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %unsqueeze_47), kwargs = {})
#   %neg_4 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_15,), kwargs = {})
#   %exp_4 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_4,), kwargs = {})
#   %add_16 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_4, 1), kwargs = {})
#   %div_4 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_15, %add_16), kwargs = {})
#   return %add_15,%div_4
triton_poi_fused__native_batch_norm_legit_no_training_silu_6 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3146752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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


# kernel path: /workspace/work/survey/cache/jo/cjopem6xyr53gw2gncom5rumsattnmgyet7mlnni2hpzoknu2a2w.py
# Topologically Sorted Source Nodes: [x_18], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_18 => add_17, add_18, mul_12, mul_13, rsqrt_6, sub_6, unsqueeze_48, unsqueeze_49, unsqueeze_50, unsqueeze_51, unsqueeze_52, unsqueeze_53, unsqueeze_54, unsqueeze_55
# Graph fragment:
#   %convolution_6 : Tensor "f32[1, 64, 64, 64][262144, 1, 4096, 64]cuda:0" = PlaceHolder[target=convolution_6]
#   %arg32_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %arg35_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %unsqueeze_48 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg32_1, -1), kwargs = {})
#   %unsqueeze_49 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_48, -1), kwargs = {})
#   %sub_6 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_6, %unsqueeze_49), kwargs = {})
#   %add_17 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg33_1, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_17,), kwargs = {})
#   %unsqueeze_50 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_6, -1), kwargs = {})
#   %unsqueeze_51 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_50, -1), kwargs = {})
#   %mul_12 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %unsqueeze_51), kwargs = {})
#   %unsqueeze_52 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg34_1, -1), kwargs = {})
#   %unsqueeze_53 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_52, -1), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_12, %unsqueeze_53), kwargs = {})
#   %unsqueeze_54 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg35_1, -1), kwargs = {})
#   %unsqueeze_55 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_54, -1), kwargs = {})
#   %add_18 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %unsqueeze_55), kwargs = {})
#   return %add_18
triton_poi_fused__native_batch_norm_legit_no_training_7 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3146752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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


# kernel path: /workspace/work/survey/cache/oe/coek5htjvqlibokw3ogs3u7x7a4whljp7e522idt6f5ai2lrjvq7.py
# Topologically Sorted Source Nodes: [x_20, x_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_20 => add_19, add_20, mul_14, mul_15, rsqrt_7, sub_7, unsqueeze_56, unsqueeze_57, unsqueeze_58, unsqueeze_59, unsqueeze_60, unsqueeze_61, unsqueeze_62, unsqueeze_63
#   x_21 => add_21, div_5, exp_5, neg_5
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 128, 64, 64][524288, 1, 8192, 128]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg37_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %arg38_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %arg39_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg40_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %add_20 : Tensor "f32[1, 128, 64, 64][524288, 1, 8192, 128]cuda:0" = PlaceHolder[target=add_20]
#   %unsqueeze_56 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg37_1, -1), kwargs = {})
#   %unsqueeze_57 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_56, -1), kwargs = {})
#   %sub_7 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_7, %unsqueeze_57), kwargs = {})
#   %add_19 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg38_1, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %unsqueeze_58 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_7, -1), kwargs = {})
#   %unsqueeze_59 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_58, -1), kwargs = {})
#   %mul_14 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %unsqueeze_59), kwargs = {})
#   %unsqueeze_60 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg39_1, -1), kwargs = {})
#   %unsqueeze_61 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_60, -1), kwargs = {})
#   %mul_15 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %unsqueeze_61), kwargs = {})
#   %unsqueeze_62 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg40_1, -1), kwargs = {})
#   %unsqueeze_63 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_62, -1), kwargs = {})
#   %add_20 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %unsqueeze_63), kwargs = {})
#   %neg_5 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_20,), kwargs = {})
#   %exp_5 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_5,), kwargs = {})
#   %add_21 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_5, 1), kwargs = {})
#   %div_5 : Tensor "f32[1, 128, 64, 64][524288, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_20, %add_21), kwargs = {})
#   return %add_20,%div_5
triton_poi_fused__native_batch_norm_legit_no_training_silu_8 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6293504}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 524288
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


# kernel path: /workspace/work/survey/cache/3p/c3pilynpwhlkbjwmeexvacgbqjn3fvjcijv6vy7jktkffbrsnusr.py
# Topologically Sorted Source Nodes: [x_26, x_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
# Source node to ATen node mapping:
#   x_26 => add_25, add_26, mul_18, mul_19, rsqrt_9, sub_9, unsqueeze_72, unsqueeze_73, unsqueeze_74, unsqueeze_75, unsqueeze_76, unsqueeze_77, unsqueeze_78, unsqueeze_79
#   x_27 => add_27
# Graph fragment:
#   %convolution_9 : Tensor "f32[1, 64, 64, 64][262144, 1, 4096, 64]cuda:0" = PlaceHolder[target=convolution_9]
#   %arg47_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %arg48_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %arg49_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %add_18 : Tensor "f32[1, 64, 64, 64][262144, 1, 4096, 64]cuda:0" = PlaceHolder[target=add_18]
#   %unsqueeze_72 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg47_1, -1), kwargs = {})
#   %unsqueeze_73 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_72, -1), kwargs = {})
#   %sub_9 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_9, %unsqueeze_73), kwargs = {})
#   %add_25 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg48_1, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[64][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %unsqueeze_74 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_9, -1), kwargs = {})
#   %unsqueeze_75 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_74, -1), kwargs = {})
#   %mul_18 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %unsqueeze_75), kwargs = {})
#   %unsqueeze_76 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg49_1, -1), kwargs = {})
#   %unsqueeze_77 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_76, -1), kwargs = {})
#   %mul_19 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %unsqueeze_77), kwargs = {})
#   %unsqueeze_78 : Tensor "f32[64, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg50_1, -1), kwargs = {})
#   %unsqueeze_79 : Tensor "f32[64, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_78, -1), kwargs = {})
#   %add_26 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %unsqueeze_79), kwargs = {})
#   %add_27 : Tensor "f32[1, 64, 64, 64][262144, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_26, %add_18), kwargs = {})
#   return %add_27
triton_poi_fused__native_batch_norm_legit_no_training_add_9 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_add_9', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_add_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4195328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_add_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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
    tl.store(in_out_ptr0 + (x2), tmp13, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vj/cvjniy5dpv4fnhf6brsrqdqfql3ll3zrwacur2meh4ns46cljhdo.py
# Topologically Sorted Source Nodes: [x_32, x_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_32 => add_31, add_32, mul_22, mul_23, rsqrt_11, sub_11, unsqueeze_88, unsqueeze_89, unsqueeze_90, unsqueeze_91, unsqueeze_92, unsqueeze_93, unsqueeze_94, unsqueeze_95
#   x_33 => add_33, div_8, exp_8, neg_8
# Graph fragment:
#   %convolution_11 : Tensor "f32[1, 128, 32, 32][131072, 1, 4096, 128]cuda:0" = PlaceHolder[target=convolution_11]
#   %arg57_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %arg58_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %arg59_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %arg60_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %add_32 : Tensor "f32[1, 128, 32, 32][131072, 1, 4096, 128]cuda:0" = PlaceHolder[target=add_32]
#   %unsqueeze_88 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg57_1, -1), kwargs = {})
#   %unsqueeze_89 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_88, -1), kwargs = {})
#   %sub_11 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_11, %unsqueeze_89), kwargs = {})
#   %add_31 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg58_1, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_31,), kwargs = {})
#   %unsqueeze_90 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_11, -1), kwargs = {})
#   %unsqueeze_91 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_90, -1), kwargs = {})
#   %mul_22 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %unsqueeze_91), kwargs = {})
#   %unsqueeze_92 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg59_1, -1), kwargs = {})
#   %unsqueeze_93 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_92, -1), kwargs = {})
#   %mul_23 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %unsqueeze_93), kwargs = {})
#   %unsqueeze_94 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg60_1, -1), kwargs = {})
#   %unsqueeze_95 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_94, -1), kwargs = {})
#   %add_32 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %unsqueeze_95), kwargs = {})
#   %neg_8 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_32,), kwargs = {})
#   %exp_8 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_8,), kwargs = {})
#   %add_33 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_8, 1), kwargs = {})
#   %div_8 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_32, %add_33), kwargs = {})
#   return %add_32,%div_8
triton_poi_fused__native_batch_norm_legit_no_training_silu_10 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1574912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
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


# kernel path: /workspace/work/survey/cache/z5/cz53vo7cywiew47gomyw4gvh66wdtzubxbn56347ppf5rpkk3ph6.py
# Topologically Sorted Source Nodes: [x_35], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_35 => add_34, add_35, mul_24, mul_25, rsqrt_12, sub_12, unsqueeze_100, unsqueeze_101, unsqueeze_102, unsqueeze_103, unsqueeze_96, unsqueeze_97, unsqueeze_98, unsqueeze_99
# Graph fragment:
#   %convolution_12 : Tensor "f32[1, 128, 32, 32][131072, 1, 4096, 128]cuda:0" = PlaceHolder[target=convolution_12]
#   %arg62_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %arg63_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %arg64_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %unsqueeze_96 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg62_1, -1), kwargs = {})
#   %unsqueeze_97 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_96, -1), kwargs = {})
#   %sub_12 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_12, %unsqueeze_97), kwargs = {})
#   %add_34 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg63_1, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_34,), kwargs = {})
#   %unsqueeze_98 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_12, -1), kwargs = {})
#   %unsqueeze_99 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_98, -1), kwargs = {})
#   %mul_24 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %unsqueeze_99), kwargs = {})
#   %unsqueeze_100 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg64_1, -1), kwargs = {})
#   %unsqueeze_101 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_100, -1), kwargs = {})
#   %mul_25 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %unsqueeze_101), kwargs = {})
#   %unsqueeze_102 : Tensor "f32[128, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg65_1, -1), kwargs = {})
#   %unsqueeze_103 : Tensor "f32[128, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_102, -1), kwargs = {})
#   %add_35 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %unsqueeze_103), kwargs = {})
#   return %add_35
triton_poi_fused__native_batch_norm_legit_no_training_11 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1574912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7h/c7hk2kfcnvdp7tpaxweukqpzgbbu5am664kjccgmwhlpsvddz7go.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm => var_mean, view_2
#   reshape => view
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_14]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf41,%buf42,%buf43
triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_12 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_12', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 5, 'autotune_hints': (), 'tiling_scores': {'x': 12288, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_12(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    x0 = (xindex % 8)
    x1 = xindex // 8
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (8*x0 + 64*(((x1 // 2) % 2)) + 128*((r0_2 % 16)) + 2048*(((x1 // 4) % 2)) + 4096*((((r0_2 + 128*x1) // 16) % 16)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp9, xmask)
    tl.store(out_ptr1 + (x3), tmp15, xmask)
    tl.store(out_ptr2 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p6/cp66y3tgfadvyrwn2363z6mjgci3algd54cjlyddp6klsurjlth7.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm => var_mean, view_2
#   reshape => view
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf41 : Tensor "f32[1, 1, 1, 1, 8, 64][512, 512, 512, 512, 1, 8]cuda:0" = PlaceHolder[target=buf41]
#   %buf42 : Tensor "f32[1, 1, 1, 1, 8, 64][512, 512, 512, 512, 1, 8]cuda:0" = PlaceHolder[target=buf42]
#   %buf43 : Tensor "f32[1, 1, 1, 1, 8, 64][512, 512, 512, 512, 1, 8]cuda:0" = PlaceHolder[target=buf43]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf44,%buf45,%buf46
triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 6336, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 8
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
    tmp0 = tl.load(in_ptr0 + (x0 + 8*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 8*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 8*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp3, 0)
    tmp8 = tl.where(xmask, tmp4, 0)
    tmp9 = tl.where(xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
    tl.store(out_ptr2 + (x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yf/cyf6ox6ayggo7cznv5txqhlqzhjxwjmjlt6dig6cf6zg75n4s52e.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm => var_mean, view_2
#   reshape => view
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf44 : Tensor "f32[1, 1, 1, 1, 8][8, 8, 8, 8, 1]cuda:0" = PlaceHolder[target=buf44]
#   %buf45 : Tensor "f32[1, 1, 1, 1, 8][8, 8, 8, 8, 1]cuda:0" = PlaceHolder[target=buf45]
#   %buf46 : Tensor "f32[1, 1, 1, 1, 8][8, 8, 8, 8, 1]cuda:0" = PlaceHolder[target=buf46]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_1,%buf48
triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 8},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'r0_': 96}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8
    R0_BLOCK: tl.constexpr = 8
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
    tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask, tmp3, 0)
    tmp8 = tl.where(r0_mask, tmp4, 0)
    tmp9 = tl.where(r0_mask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp13, None)
    tl.store(out_ptr1 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp14, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lo/cloaics7gb3lsa57qfefa4wvfvmdlmmk7v3lhkomm7zefjjxyiq5.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   reshape => view
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_14]
#   %getitem_1 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf48 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf48]
#   %arg72_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %arg73_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   return %add_40
triton_poi_fused__unsafe_view_clone_native_group_norm_permute_view_15 = async_compile.triton('triton_poi_fused__unsafe_view_clone_native_group_norm_permute_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_native_group_norm_permute_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_native_group_norm_permute_view_15(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 256)
    x2 = xindex // 16384
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*((x2 % 2)) + 128*((x1 % 16)) + 2048*(x2 // 2) + 4096*(x1 // 16)), None)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp12 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp2
    tmp6 = tl.full([1], 65536.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.full([1], 1e-05, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = libdevice.rsqrt(tmp9)
    tmp11 = tmp3 * tmp10
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x3), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/5g/c5gzrl4xvrkr3qosrpq7grsr3ejw4znlopberti6nlk34oseleyj.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   qkv => convolution_15
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf51 : Tensor "f32[1, 129, 4, 256][132096, 1, 33024, 129]cuda:0" = PlaceHolder[target=buf51]
#   %arg75_1 : Tensor "f32[129][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %prepare_softmax_online_default_8 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%getitem_2, -1), kwargs = {})
#   return %buf52,%buf53
triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16 = async_compile.triton('triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 8, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 128, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 8
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [1, 1])
    _tmp7_max = tl.full([XBLOCK, R0_BLOCK], float('-inf'), tl.float32)
    _tmp7_sum = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (129*r0_1 + 16512*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp0 + tmp2
        tmp4 = tl.full([1, 1], 1.0, tl.float32)
        tmp5 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
        tmp6 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])

        _tmp7_max_next, _tmp7_sum_next = triton_helpers.online_softmax_combine_with_sum(
            _tmp7_max, _tmp7_sum, tmp5, tmp6,
            False, False
        )

        _tmp7_max = tl.where(r0_mask & xmask, _tmp7_max_next, _tmp7_max)
        _tmp7_sum = tl.where(r0_mask & xmask, _tmp7_sum_next, _tmp7_sum)

    tmp7, tmp8 = triton_helpers.online_softmax_reduce(
        _tmp7_max, _tmp7_sum, 1,
        False, False)
    tmp7 = tmp7[:, None]
    tmp8 = tmp8[:, None]
    tl.store(out_ptr0 + (x0), tmp7, xmask)
    tl.store(out_ptr1 + (x0), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ot/cot3pi2igwyzyjvx2osgxnvvrplmoa5uwlynx2ygdmodayyqgubx.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   qkv => convolution_15
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf52 : Tensor "f32[1, 1, 4, 1, 2][8, 8, 2, 8, 1]cuda:0" = PlaceHolder[target=buf52]
#   %buf53 : Tensor "f32[1, 1, 4, 1, 2][8, 8, 2, 8, 1]cuda:0" = PlaceHolder[target=buf53]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %prepare_softmax_online_default_8 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%getitem_2, -1), kwargs = {})
#   return %getitem_85,%getitem_86
triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17 = async_compile.triton('triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 32, 'r0_': 16}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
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
    tmp2 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp2, float("-inf"))
    tmp6 = tl.where(r0_mask & xmask, tmp3, 0)

    tmp4, tmp7 = triton_helpers.online_softmax_reduce(
        tmp5, tmp6, 1,
        False, False)
    tmp4 = tmp4[:, None]
    tmp7 = tmp7[:, None]
    tl.store(out_ptr0 + (x0), tmp4, xmask)
    tl.store(out_ptr1 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m3/cm3uxrabrz2nq7zpjnswhcni3afdj2cwmxtcsvsnfnnmtvcrymxo.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, context_scores, mul, context_vector], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   context_scores => div_10, exp_default_8, sub_tensor_8
#   context_vector => sum_2
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   mul => mul_30
#   qkv => convolution_15
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf51 : Tensor "f32[1, 129, 4, 256][132096, 1, 33024, 129]cuda:0" = PlaceHolder[target=buf51]
#   %arg75_1 : Tensor "f32[129][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %getitem_85 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_85]
#   %getitem_86 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_86]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %sub_tensor_8 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_2, %getitem_85), kwargs = {})
#   %exp_default_8 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_8,), kwargs = {})
#   %div_10 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_8, %getitem_86), kwargs = {})
#   %mul_30 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_3, %div_10), kwargs = {})
#   %sum_2 : Tensor "f32[1, 64, 4, 1][256, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_30, [-1], True), kwargs = {})
#   return %buf56
triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18 = async_compile.triton('triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 266496, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 64)
    x4 = xindex // 64
    tmp1 = tl.load(in_ptr1 + (1 + x0), xmask, eviction_policy='evict_last')
    tmp4 = tl.load(in_ptr1 + (0))
    tmp5 = tl.broadcast_to(tmp4, [1, 1])
    x2 = xindex // 128
    tmp7 = tl.load(in_ptr2 + (x2), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x2), xmask, eviction_policy='evict_last')
    _tmp14 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x5 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        tmp0 = tl.load(in_ptr0 + (1 + x0 + 129*r0_3 + 16512*x4), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tl.load(in_ptr0 + (129*r0_3 + 16512*x4), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp6 = tmp3 + tmp5
        tmp8 = tmp6 - tmp7
        tmp9 = libdevice.exp(tmp8)
        tmp11 = (tmp9 / tmp10)
        tmp12 = tmp2 * tmp11
        tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
        tmp15 = _tmp14 + tmp13
        _tmp14 = tl.where(r0_mask & xmask, tmp15, _tmp14)
    tmp14 = tl.sum(_tmp14, 1)[:, None]
    tl.store(out_ptr0 + (x5), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vh/cvhfwar2u6ksepvycwqq4ppmvxrois564qu5jm2cd6h3frnqchu3.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, context_scores, mul, context_vector], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   context_scores => div_10, exp_default_8, sub_tensor_8
#   context_vector => sum_2
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   mul => mul_30
#   qkv => convolution_15
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf56 : Tensor "f32[1, 64, 4, 1, 2][512, 1, 128, 512, 64]cuda:0" = PlaceHolder[target=buf56]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %sub_tensor_8 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_2, %getitem_85), kwargs = {})
#   %exp_default_8 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_8,), kwargs = {})
#   %div_10 : Tensor "f32[1, 1, 4, 256][1024, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_8, %getitem_86), kwargs = {})
#   %mul_30 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_3, %div_10), kwargs = {})
#   %sum_2 : Tensor "f32[1, 64, 4, 1][256, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_30, [-1], True), kwargs = {})
#   return %sum_2
triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19 = async_compile.triton('triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'y': 64, 'x': 4, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'y': 2048, 'x': 1024, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19(in_ptr0, out_ptr0, ynumel, xnumel, r0_numel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 4
    r0_numel = 2
    R0_BLOCK: tl.constexpr = 2
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :, None]
    xmask = xindex < xnumel
    r0_index = tl.arange(0, R0_BLOCK)[None, None, :]
    r0_offset = 0
    r0_mask = r0_index < r0_numel
    roffset = r0_offset
    rindex = r0_index
    r0_2 = r0_index
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 64*r0_2 + 128*x1), r0_mask & xmask & ymask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [YBLOCK, XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask & ymask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 2)[:, :, None].to(tl.float32)
    tl.store(out_ptr0 + (x1 + 4*y0), tmp4, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h6/ch6aplswav6titm3r3yf6on52h2cutwe7d23li3n3wl6raj5tfvu.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
# Source node to ATen node mapping:
#   expand_as => expand
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   out => mul_31
#   qkv => convolution_15
#   relu => relu
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
# Graph fragment:
#   %buf51 : Tensor "f32[1, 129, 4, 256][132096, 1, 33024, 129]cuda:0" = PlaceHolder[target=buf51]
#   %arg75_1 : Tensor "f32[129][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %sum_2 : Tensor "f32[1, 64, 4, 1][256, 4, 1, 256]cuda:0" = PlaceHolder[target=sum_2]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %relu : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_4,), kwargs = {})
#   %expand : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_2, [1, 64, 4, 256]), kwargs = {})
#   %mul_31 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, %expand), kwargs = {})
#   return %mul_31
triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786688}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x3 = xindex // 64
    x2 = xindex // 16384
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (65 + x0 + 129*x3), None)
    tmp1 = tl.load(in_ptr1 + (65 + x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x2 + 4*x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tl.store(out_ptr0 + (x4), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ly/clykhej2b5c7adwsuyawhuu3wuoqv54smapbwxqghcgjlo5nv2fb.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as => expand
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   group_norm_1 => var_mean_1, view_4
#   out => mul_31
#   out_1 => convolution_16
#   qkv => convolution_15
#   relu => relu
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
#   x_42 => add_41
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_14]
#   %buf59 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf59]
#   %arg77_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %relu : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_4,), kwargs = {})
#   %expand : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_2, [1, 64, 4, 256]), kwargs = {})
#   %mul_31 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, %expand), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_31, %arg76_1, %arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %convolution_16), kwargs = {})
#   %view_4 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_4, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf60,%buf61,%buf62
triton_per_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_21 = async_compile.triton('triton_per_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_21', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 5, 'autotune_hints': (), 'tiling_scores': {'x': 12288, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_21(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    x0 = (xindex % 8)
    x1 = xindex // 8
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (8*x0 + 64*(((x1 // 2) % 2)) + 128*((r0_2 % 16)) + 2048*(((x1 // 4) % 2)) + 4096*((((r0_2 + 128*x1) // 16) % 16)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (8*x0 + 64*(((r0_2 + 128*x1) % 1024)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (8*x0 + (x1 // 8)), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp19, xmask)
    tl.store(out_ptr2 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ry/cryrn2wd6gjpthy3zwhy3lsb7f76iikeqf4fkiydujmlddmsu2mq.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as => expand
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   group_norm_1 => add_42, add_43, mul_32, mul_33, rsqrt_15, sub_16, unsqueeze_118, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, var_mean_1, view_4, view_5
#   out => mul_31
#   out_1 => convolution_16
#   qkv => convolution_15
#   relu => relu
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
#   x_42 => add_41
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_14]
#   %buf59 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf59]
#   %arg77_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %getitem_6 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_6]
#   %buf67 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf67]
#   %arg78_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %arg79_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg79_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %relu : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_4,), kwargs = {})
#   %expand : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_2, [1, 64, 4, 256]), kwargs = {})
#   %mul_31 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, %expand), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_31, %arg76_1, %arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %convolution_16), kwargs = {})
#   %view_4 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_4, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_4, %getitem_6), kwargs = {})
#   %add_42 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_5, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_32 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_15), kwargs = {})
#   %view_5 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_32, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg78_1, 0), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, 2), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_119, 3), kwargs = {})
#   %mul_33 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %unsqueeze_120), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, 0), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_121, 2), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, 3), kwargs = {})
#   %add_43 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_123), kwargs = {})
#   return %add_43
triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_22 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1049344}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 256)
    x2 = xindex // 16384
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*((x2 % 2)) + 128*((x1 % 16)) + 2048*(x2 // 2) + 4096*(x1 // 16)), None)
    tmp1 = tl.load(in_ptr1 + (x3), None)
    tmp2 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp8 = tl.load(in_ptr4 + (0))
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK])
    tmp16 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp4 - tmp6
    tmp10 = tl.full([1], 65536.0, tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tl.full([1], 1e-05, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tmp15 = tmp7 * tmp14
    tmp17 = tmp15 * tmp16
    tmp19 = tmp17 + tmp18
    tl.store(out_ptr0 + (x3), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/b5/cb5sn2czjh2vr7jqd3xkcq6nnyy265j2urdpvvwk2eawyffhssd2.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43, x_44], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as => expand
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   group_norm_1 => add_42, add_43, mul_32, mul_33, rsqrt_15, sub_16, unsqueeze_118, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, var_mean_1, view_4, view_5
#   out => mul_31
#   out_1 => convolution_16
#   qkv => convolution_15
#   relu => relu
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
#   x_42 => add_41
#   x_43 => convolution_17
#   x_44 => add_44, div_11, exp_11, neg_10
# Graph fragment:
#   %buf70 : Tensor "f32[1, 128, 4, 256][131072, 1, 32768, 128]cuda:0" = PlaceHolder[target=buf70]
#   %arg81_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg81_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %relu : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_4,), kwargs = {})
#   %expand : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_2, [1, 64, 4, 256]), kwargs = {})
#   %mul_31 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, %expand), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_31, %arg76_1, %arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %convolution_16), kwargs = {})
#   %view_4 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_4, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_4, %getitem_6), kwargs = {})
#   %add_42 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_5, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_32 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_15), kwargs = {})
#   %view_5 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_32, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg78_1, 0), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, 2), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_119, 3), kwargs = {})
#   %mul_33 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %unsqueeze_120), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, 0), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_121, 2), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, 3), kwargs = {})
#   %add_43 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_123), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_43, %arg80_1, %arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_10 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_17,), kwargs = {})
#   %exp_11 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_44 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_11, 1), kwargs = {})
#   %div_11 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_17, %add_44), kwargs = {})
#   return %div_11
triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1573376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vn/cvnjpdkjqhgwrifm4rxlta7fd3szatcjuwnzl4yvejrvg5e3mo4u.py
# Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43, x_44, x_46, x_47], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as => expand
#   group_norm => add_39, add_40, mul_28, mul_29, rsqrt_14, sub_14, unsqueeze_112, unsqueeze_113, unsqueeze_114, unsqueeze_115, unsqueeze_116, unsqueeze_117, var_mean, view_2, view_3
#   group_norm_1 => add_42, add_43, mul_32, mul_33, rsqrt_15, sub_16, unsqueeze_118, unsqueeze_119, unsqueeze_120, unsqueeze_121, unsqueeze_122, unsqueeze_123, var_mean_1, view_4, view_5
#   out => mul_31
#   out_1 => convolution_16
#   qkv => convolution_15
#   relu => relu
#   reshape => view
#   split => split_with_sizes
#   x_40 => permute
#   x_41 => clone, view_1
#   x_42 => add_41
#   x_43 => convolution_17
#   x_44 => add_44, div_11, exp_11, neg_10
#   x_46 => convolution_18
#   x_47 => add_45
# Graph fragment:
#   %convolution_14 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0" = PlaceHolder[target=convolution_14]
#   %buf59 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf59]
#   %arg77_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg77_1]
#   %buf72 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf72]
#   %arg83_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg83_1]
#   %view : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_14, [1, 64, 16, 2, 16, 2]), kwargs = {})
#   %permute : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 32, 1, 64, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %view_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 64, 4, 256]), kwargs = {})
#   %view_2 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_2, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_2, %getitem_1), kwargs = {})
#   %add_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_39,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_14), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_28, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_112 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg72_1, 0), kwargs = {})
#   %unsqueeze_113 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_112, 2), kwargs = {})
#   %unsqueeze_114 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_113, 3), kwargs = {})
#   %mul_29 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_3, %unsqueeze_114), kwargs = {})
#   %unsqueeze_115 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg73_1, 0), kwargs = {})
#   %unsqueeze_116 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_115, 2), kwargs = {})
#   %unsqueeze_117 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_116, 3), kwargs = {})
#   %add_40 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %unsqueeze_117), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_40, %arg74_1, %arg75_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_15, [1, 64, 64], 1), kwargs = {})
#   %relu : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_4,), kwargs = {})
#   %expand : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_2, [1, 64, 4, 256]), kwargs = {})
#   %mul_31 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu, %expand), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_31, %arg76_1, %arg77_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_1, %convolution_16), kwargs = {})
#   %view_4 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_41, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_4, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_4, %getitem_6), kwargs = {})
#   %add_42 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_5, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_32 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_15), kwargs = {})
#   %view_5 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_32, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_118 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg78_1, 0), kwargs = {})
#   %unsqueeze_119 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_118, 2), kwargs = {})
#   %unsqueeze_120 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_119, 3), kwargs = {})
#   %mul_33 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_5, %unsqueeze_120), kwargs = {})
#   %unsqueeze_121 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg79_1, 0), kwargs = {})
#   %unsqueeze_122 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_121, 2), kwargs = {})
#   %unsqueeze_123 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_122, 3), kwargs = {})
#   %add_43 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_33, %unsqueeze_123), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_43, %arg80_1, %arg81_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_10 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_17,), kwargs = {})
#   %exp_11 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_10,), kwargs = {})
#   %add_44 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_11, 1), kwargs = {})
#   %div_11 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_17, %add_44), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_11, %arg82_1, %arg83_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %convolution_18), kwargs = {})
#   return %add_45
triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_24 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_24', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1311232}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 256)
    x2 = xindex // 16384
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*((x2 % 2)) + 128*((x1 % 16)) + 2048*(x2 // 2) + 4096*(x1 // 16)), None)
    tmp1 = tl.load(in_out_ptr0 + (x3), None)
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x3), None)
    tmp6 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gq/cgqucprdec5uh7kpwmtbakprwksqdimiuxjnjlfnyv7gjat46ohi.py
# Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm_2 => var_mean_2, view_6
# Graph fragment:
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=add_45]
#   %view_6 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_6, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf74,%buf75,%buf76
triton_per_fused_native_group_norm_25 = async_compile.triton('triton_per_fused_native_group_norm_25', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_group_norm_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 5, 'autotune_hints': (), 'tiling_scores': {'x': 12288, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_group_norm_25(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    x0 = (xindex % 8)
    x1 = xindex // 8
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (8*x0 + 64*(((r0_2 + 128*x1) % 1024)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp9, xmask)
    tl.store(out_ptr1 + (x3), tmp15, xmask)
    tl.store(out_ptr2 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qd/cqdwoibvmfjxu6dlyyggzarybhtmnyhgj4ipoqa6twkoof4624ey.py
# Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm_2 => add_46, add_47, mul_34, mul_35, rsqrt_16, sub_17, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, var_mean_2, view_6, view_7
# Graph fragment:
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=add_45]
#   %getitem_8 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_8]
#   %buf81 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf81]
#   %arg84_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg84_1]
#   %arg85_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg85_1]
#   %view_6 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_6, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_6, %getitem_8), kwargs = {})
#   %add_46 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_34 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_16), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_34, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, 0), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, 2), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_125, 3), kwargs = {})
#   %mul_35 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %unsqueeze_126), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, 0), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_127, 2), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, 3), kwargs = {})
#   %add_47 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_129), kwargs = {})
#   return %add_47
triton_poi_fused_native_group_norm_26 = async_compile.triton('triton_poi_fused_native_group_norm_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_native_group_norm_26', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_native_group_norm_26(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp12 = tl.load(in_ptr3 + (x0), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp2
    tmp6 = tl.full([1], 65536.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.full([1], 1e-05, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = libdevice.rsqrt(tmp9)
    tmp11 = tmp3 * tmp10
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x2), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jx/cjx2tgivbchwsgf2k5v3ycrr4zntowvgbtzyq65lat46wpal6ma5.py
# Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_1 => expand_1
#   group_norm_2 => add_46, add_47, mul_34, mul_35, rsqrt_16, sub_17, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, var_mean_2, view_6, view_7
#   group_norm_3 => var_mean_3, view_8
#   out_3 => mul_37
#   out_4 => convolution_20
#   qkv_1 => convolution_19
#   relu_1 => relu_1
#   split_1 => split_with_sizes_1
#   x_48 => add_48
# Graph fragment:
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=add_45]
#   %buf92 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf92]
#   %arg89_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %view_6 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_6, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_6, %getitem_8), kwargs = {})
#   %add_46 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_34 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_16), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_34, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, 0), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, 2), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_125, 3), kwargs = {})
#   %mul_35 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %unsqueeze_126), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, 0), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_127, 2), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, 3), kwargs = {})
#   %add_47 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_129), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_47, %arg86_1, %arg87_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_1 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_19, [1, 64, 64], 1), kwargs = {})
#   %relu_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_11,), kwargs = {})
#   %expand_1 : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_4, [1, 64, 4, 256]), kwargs = {})
#   %mul_37 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_1, %expand_1), kwargs = {})
#   %convolution_20 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_37, %arg88_1, %arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_48 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %convolution_20), kwargs = {})
#   %view_8 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_48, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_8, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf93,%buf94,%buf95
triton_per_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_27 = async_compile.triton('triton_per_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_27', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 5, 'autotune_hints': (), 'tiling_scores': {'x': 12288, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_27(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
    r0_numel = 128
    R0_BLOCK: tl.constexpr = 128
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
    x0 = (xindex % 8)
    x1 = xindex // 8
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (8*x0 + 64*(((r0_2 + 128*x1) % 1024)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (8*x0 + 64*(((r0_2 + 128*x1) % 1024)) + (x1 // 8)), xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (8*x0 + (x1 // 8)), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp13, xmask)
    tl.store(out_ptr1 + (x3), tmp19, xmask)
    tl.store(out_ptr2 + (x3), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ul/culaub7z76mlryrecx2qvotpyi6vqbok3b2ejwnre6gjyhpide7n.py
# Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_1 => expand_1
#   group_norm_2 => add_46, add_47, mul_34, mul_35, rsqrt_16, sub_17, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, var_mean_2, view_6, view_7
#   group_norm_3 => add_49, add_50, mul_38, mul_39, rsqrt_17, sub_19, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135, var_mean_3, view_8, view_9
#   out_3 => mul_37
#   out_4 => convolution_20
#   qkv_1 => convolution_19
#   relu_1 => relu_1
#   split_1 => split_with_sizes_1
#   x_48 => add_48
# Graph fragment:
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=add_45]
#   %buf92 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf92]
#   %arg89_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %getitem_13 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf100 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf100]
#   %arg90_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %arg91_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg91_1]
#   %view_6 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_6, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_6, %getitem_8), kwargs = {})
#   %add_46 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_34 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_16), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_34, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, 0), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, 2), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_125, 3), kwargs = {})
#   %mul_35 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %unsqueeze_126), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, 0), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_127, 2), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, 3), kwargs = {})
#   %add_47 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_129), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_47, %arg86_1, %arg87_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_1 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_19, [1, 64, 64], 1), kwargs = {})
#   %relu_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_11,), kwargs = {})
#   %expand_1 : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_4, [1, 64, 4, 256]), kwargs = {})
#   %mul_37 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_1, %expand_1), kwargs = {})
#   %convolution_20 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_37, %arg88_1, %arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_48 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %convolution_20), kwargs = {})
#   %view_8 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_48, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_8, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_8, %getitem_13), kwargs = {})
#   %add_49 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_49,), kwargs = {})
#   %mul_38 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_17), kwargs = {})
#   %view_9 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_38, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, 0), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, 2), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_131, 3), kwargs = {})
#   %mul_39 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, %unsqueeze_132), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg91_1, 0), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_133, 2), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, 3), kwargs = {})
#   %add_50 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_135), kwargs = {})
#   return %add_50
triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_28 = async_compile.triton('triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1049344}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr1 + (x2), None)
    tmp2 = tl.load(in_ptr2 + (x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (0))
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK])
    tmp8 = tl.load(in_ptr4 + (0))
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK])
    tmp16 = tl.load(in_ptr5 + (x0), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_ptr6 + (x0), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp4 - tmp6
    tmp10 = tl.full([1], 65536.0, tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tl.full([1], 1e-05, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tmp15 = tmp7 * tmp14
    tmp17 = tmp15 * tmp16
    tmp19 = tmp17 + tmp18
    tl.store(out_ptr0 + (x2), tmp19, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4h/c4hplop2vzp7l7zo7j5lnut4lit354hnsqlgo7bux6lnk3rcupii.py
# Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3, x_49, x_50, x_52, x_53, x_54], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_1 => expand_1
#   group_norm_2 => add_46, add_47, mul_34, mul_35, rsqrt_16, sub_17, unsqueeze_124, unsqueeze_125, unsqueeze_126, unsqueeze_127, unsqueeze_128, unsqueeze_129, var_mean_2, view_6, view_7
#   group_norm_3 => add_49, add_50, mul_38, mul_39, rsqrt_17, sub_19, unsqueeze_130, unsqueeze_131, unsqueeze_132, unsqueeze_133, unsqueeze_134, unsqueeze_135, var_mean_3, view_8, view_9
#   out_3 => mul_37
#   out_4 => convolution_20
#   qkv_1 => convolution_19
#   relu_1 => relu_1
#   split_1 => split_with_sizes_1
#   x_48 => add_48
#   x_49 => convolution_21
#   x_50 => add_51, div_13, exp_13, neg_11
#   x_52 => convolution_22
#   x_53 => add_52
#   x_54 => view_10
# Graph fragment:
#   %add_45 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=add_45]
#   %buf92 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf92]
#   %arg89_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %buf105 : Tensor "f32[1, 64, 4, 256][65536, 1, 16384, 64]cuda:0" = PlaceHolder[target=buf105]
#   %arg95_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %view_6 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_6, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_6, %getitem_8), kwargs = {})
#   %add_46 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_7, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_34 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_16), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_34, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_124 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg84_1, 0), kwargs = {})
#   %unsqueeze_125 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_124, 2), kwargs = {})
#   %unsqueeze_126 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_125, 3), kwargs = {})
#   %mul_35 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_7, %unsqueeze_126), kwargs = {})
#   %unsqueeze_127 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg85_1, 0), kwargs = {})
#   %unsqueeze_128 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_127, 2), kwargs = {})
#   %unsqueeze_129 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_128, 3), kwargs = {})
#   %add_47 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_35, %unsqueeze_129), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 129, 4, 256][132096, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_47, %arg86_1, %arg87_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_1 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_19, [1, 64, 64], 1), kwargs = {})
#   %relu_1 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_11,), kwargs = {})
#   %expand_1 : Tensor "f32[1, 64, 4, 256][256, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_4, [1, 64, 4, 256]), kwargs = {})
#   %mul_37 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_1, %expand_1), kwargs = {})
#   %convolution_20 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_37, %arg88_1, %arg89_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_48 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_45, %convolution_20), kwargs = {})
#   %view_8 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_48, [1, 1, 64, 1024]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_8, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_8, %getitem_13), kwargs = {})
#   %add_49 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-05), kwargs = {})
#   %rsqrt_17 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_49,), kwargs = {})
#   %mul_38 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_17), kwargs = {})
#   %view_9 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_38, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_130 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg90_1, 0), kwargs = {})
#   %unsqueeze_131 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_130, 2), kwargs = {})
#   %unsqueeze_132 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_131, 3), kwargs = {})
#   %mul_39 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, %unsqueeze_132), kwargs = {})
#   %unsqueeze_133 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg91_1, 0), kwargs = {})
#   %unsqueeze_134 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_133, 2), kwargs = {})
#   %unsqueeze_135 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_134, 3), kwargs = {})
#   %add_50 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %unsqueeze_135), kwargs = {})
#   %convolution_21 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_50, %arg92_1, %arg93_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_11 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_21,), kwargs = {})
#   %exp_13 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_11,), kwargs = {})
#   %add_51 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_13, 1), kwargs = {})
#   %div_13 : Tensor "f32[1, 128, 4, 256][131072, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_21, %add_51), kwargs = {})
#   %convolution_22 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_13, %arg94_1, %arg95_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_52 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %convolution_22), kwargs = {})
#   %view_10 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_52, [1, 1, 64, 1024]), kwargs = {})
#   return %view_10
triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_29 = async_compile.triton('triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_29', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 786944}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_29(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 64
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 64*y0), xmask)
    tmp1 = tl.load(in_ptr1 + (x1 + 64*y0), xmask)
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 64*y0), xmask)
    tmp6 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(out_ptr0 + (y0 + 1024*x1), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cw/ccwrprucgc4xvpyd6h6vytnmfizmajbilkwuyiwg2zrt55wgm6qw.py
# Topologically Sorted Source Nodes: [x_54], Original ATen: [aten.native_group_norm]
# Source node to ATen node mapping:
#   x_54 => var_mean_4
# Graph fragment:
#   %view_10 : Tensor "f32[1, 1, 64, 1024][65536, 1024, 1024, 1]cuda:0" = PlaceHolder[target=view_10]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_10, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %buf107,%buf108,%buf109
triton_red_fused_native_group_norm_30 = async_compile.triton('triton_red_fused_native_group_norm_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 8, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_native_group_norm_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 192, 'r0_': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_native_group_norm_30(in_ptr0, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 8
    r0_numel = 8192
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
        tmp0 = tl.load(in_ptr0 + (r0_1 + 8192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tl.store(out_ptr0 + (x0), tmp2, xmask)
    tl.store(out_ptr1 + (x0), tmp6, xmask)
    tl.store(out_ptr2 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/u7/cu7huufmozh3b4kjsuhytrlkbou3lrhj4y5v6w6vbqbvdxspzyir.py
# Topologically Sorted Source Nodes: [x_54, reshape_2, x_55, x_56], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   reshape_2 => view_12
#   x_54 => add_53, add_54, mul_40, mul_41, rsqrt_18, sub_20, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, var_mean_4, view_11
#   x_55 => permute_1
#   x_56 => clone_1
# Graph fragment:
#   %view_10 : Tensor "f32[1, 1, 64, 1024][65536, 1024, 1024, 1]cuda:0" = PlaceHolder[target=view_10]
#   %getitem_15 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_15]
#   %buf111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf111]
#   %arg96_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %arg97_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_10, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_10, %getitem_15), kwargs = {})
#   %add_53 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_53,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_18), kwargs = {})
#   %view_11 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_40, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_136 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg96_1, 0), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, 2), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_137, 3), kwargs = {})
#   %mul_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_11, %unsqueeze_138), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, 0), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_139, 2), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, 3), kwargs = {})
#   %add_54 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_141), kwargs = {})
#   %view_12 : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_54, [1, 64, 2, 2, 16, 16]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 16, 512, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_1
triton_poi_fused_clone_native_group_norm_permute_view_31 = async_compile.triton('triton_poi_fused_clone_native_group_norm_permute_view_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_group_norm_permute_view_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 524800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_group_norm_permute_view_31(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 16)
    x2 = ((xindex // 32) % 2)
    x3 = ((xindex // 64) % 16)
    x4 = xindex // 1024
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x1 + 16*x3 + 256*x0 + 512*x2 + 1024*x4), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp12 = tl.load(in_ptr3 + (x4), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x4), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp2
    tmp6 = tl.full([1], 65536.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.full([1], 1e-05, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = libdevice.rsqrt(tmp9)
    tmp11 = tmp3 * tmp10
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x5), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/aa/caa3kfbvpirhwnbmjnbt2qc5un4fddfvdydn3eo5w3re7ws6637s.py
# Topologically Sorted Source Nodes: [x_54, reshape_2, x_55, x_56, x_57], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   reshape_2 => view_12
#   x_54 => add_53, add_54, mul_40, mul_41, rsqrt_18, sub_20, unsqueeze_136, unsqueeze_137, unsqueeze_138, unsqueeze_139, unsqueeze_140, unsqueeze_141, var_mean_4, view_11
#   x_55 => permute_1
#   x_56 => clone_1, view_13
#   x_57 => convolution_23
# Graph fragment:
#   %clone_1 : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0" = PlaceHolder[target=clone_1]
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_10, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_10, %getitem_15), kwargs = {})
#   %add_53 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_53,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 1, 64, 1024][65536, 65536, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_18), kwargs = {})
#   %view_11 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_40, [1, 64, 4, 256]), kwargs = {})
#   %unsqueeze_136 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg96_1, 0), kwargs = {})
#   %unsqueeze_137 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_136, 2), kwargs = {})
#   %unsqueeze_138 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_137, 3), kwargs = {})
#   %mul_41 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_11, %unsqueeze_138), kwargs = {})
#   %unsqueeze_139 : Tensor "f32[1, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg97_1, 0), kwargs = {})
#   %unsqueeze_140 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_139, 2), kwargs = {})
#   %unsqueeze_141 : Tensor "f32[1, 64, 1, 1][64, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_140, 3), kwargs = {})
#   %add_54 : Tensor "f32[1, 64, 4, 256][65536, 1024, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %unsqueeze_141), kwargs = {})
#   %view_12 : Tensor "f32[1, 64, 2, 2, 16, 16][65536, 1024, 512, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_54, [1, 64, 2, 2, 16, 16]), kwargs = {})
#   %permute_1 : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 16, 512, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 64, 16, 2, 16, 2][65536, 1024, 64, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   %view_13 : Tensor "f32[1, 64, 32, 32][65536, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_1, [1, 64, 32, 32]), kwargs = {})
#   %convolution_23 : Tensor "f32[1, 128, 32, 32][131072, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_13, %arg98_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf114
triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_32 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_32', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_32(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/bv/cbvabupb2mqubofgi4kryl6526m3km67myh6ld67cvsbbowvft2c.py
# Topologically Sorted Source Nodes: [x_60, x_61], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_60 => add_57, add_58, mul_44, mul_45, rsqrt_20, sub_22, unsqueeze_150, unsqueeze_151, unsqueeze_152, unsqueeze_153, unsqueeze_154, unsqueeze_155, unsqueeze_156, unsqueeze_157
#   x_61 => add_59, div_14, exp_14, neg_12
# Graph fragment:
#   %convolution_24 : Tensor "f32[1, 256, 32, 32][262144, 1, 8192, 256]cuda:0" = PlaceHolder[target=convolution_24]
#   %arg104_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %arg105_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %arg106_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %arg107_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg107_1]
#   %add_58 : Tensor "f32[1, 256, 32, 32][262144, 1, 8192, 256]cuda:0" = PlaceHolder[target=add_58]
#   %unsqueeze_150 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg104_1, -1), kwargs = {})
#   %unsqueeze_151 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_150, -1), kwargs = {})
#   %sub_22 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_24, %unsqueeze_151), kwargs = {})
#   %add_57 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg105_1, 1e-05), kwargs = {})
#   %rsqrt_20 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %unsqueeze_152 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_20, -1), kwargs = {})
#   %unsqueeze_153 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_152, -1), kwargs = {})
#   %mul_44 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %unsqueeze_153), kwargs = {})
#   %unsqueeze_154 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg106_1, -1), kwargs = {})
#   %unsqueeze_155 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_154, -1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %unsqueeze_155), kwargs = {})
#   %unsqueeze_156 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg107_1, -1), kwargs = {})
#   %unsqueeze_157 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_156, -1), kwargs = {})
#   %add_58 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %unsqueeze_157), kwargs = {})
#   %neg_12 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_58,), kwargs = {})
#   %exp_14 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_12,), kwargs = {})
#   %add_59 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_14, 1), kwargs = {})
#   %div_14 : Tensor "f32[1, 256, 32, 32][262144, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_58, %add_59), kwargs = {})
#   return %add_58,%div_14
triton_poi_fused__native_batch_norm_legit_no_training_silu_33 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_33', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_33', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3149824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_33(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 262144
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vp/cvp5btb2xg7iccyvfj7i5laja4g5yusvohhhz57jmzkrta5j4cbj.py
# Topologically Sorted Source Nodes: [x_63, x_64], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_63 => add_60, add_61, mul_46, mul_47, rsqrt_21, sub_23, unsqueeze_158, unsqueeze_159, unsqueeze_160, unsqueeze_161, unsqueeze_162, unsqueeze_163, unsqueeze_164, unsqueeze_165
#   x_64 => add_62, div_15, exp_15, neg_13
# Graph fragment:
#   %convolution_25 : Tensor "f32[1, 256, 16, 16][65536, 1, 4096, 256]cuda:0" = PlaceHolder[target=convolution_25]
#   %arg109_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %arg110_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %arg111_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg111_1]
#   %arg112_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg112_1]
#   %add_61 : Tensor "f32[1, 256, 16, 16][65536, 1, 4096, 256]cuda:0" = PlaceHolder[target=add_61]
#   %unsqueeze_158 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg109_1, -1), kwargs = {})
#   %unsqueeze_159 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_158, -1), kwargs = {})
#   %sub_23 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_25, %unsqueeze_159), kwargs = {})
#   %add_60 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg110_1, 1e-05), kwargs = {})
#   %rsqrt_21 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_60,), kwargs = {})
#   %unsqueeze_160 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_21, -1), kwargs = {})
#   %unsqueeze_161 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_160, -1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %unsqueeze_161), kwargs = {})
#   %unsqueeze_162 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg111_1, -1), kwargs = {})
#   %unsqueeze_163 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_162, -1), kwargs = {})
#   %mul_47 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %unsqueeze_163), kwargs = {})
#   %unsqueeze_164 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg112_1, -1), kwargs = {})
#   %unsqueeze_165 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_164, -1), kwargs = {})
#   %add_61 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %unsqueeze_165), kwargs = {})
#   %neg_13 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_61,), kwargs = {})
#   %exp_15 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_13,), kwargs = {})
#   %add_62 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_15, 1), kwargs = {})
#   %div_15 : Tensor "f32[1, 256, 16, 16][65536, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_61, %add_62), kwargs = {})
#   return %add_61,%div_15
triton_poi_fused__native_batch_norm_legit_no_training_silu_34 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_34', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 790528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_34(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m6/cm6holbgslokg56oa3ezpbea4bqfa5sahqgclsoj5t5h5ncbayiw.py
# Topologically Sorted Source Nodes: [x_66], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_66 => add_63, add_64, mul_48, mul_49, rsqrt_22, sub_24, unsqueeze_166, unsqueeze_167, unsqueeze_168, unsqueeze_169, unsqueeze_170, unsqueeze_171, unsqueeze_172, unsqueeze_173
# Graph fragment:
#   %convolution_26 : Tensor "f32[1, 192, 16, 16][49152, 1, 3072, 192]cuda:0" = PlaceHolder[target=convolution_26]
#   %arg114_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %arg115_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %arg116_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %unsqueeze_166 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg114_1, -1), kwargs = {})
#   %unsqueeze_167 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_166, -1), kwargs = {})
#   %sub_24 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_26, %unsqueeze_167), kwargs = {})
#   %add_63 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg115_1, 1e-05), kwargs = {})
#   %rsqrt_22 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_63,), kwargs = {})
#   %unsqueeze_168 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_22, -1), kwargs = {})
#   %unsqueeze_169 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_168, -1), kwargs = {})
#   %mul_48 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %unsqueeze_169), kwargs = {})
#   %unsqueeze_170 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg116_1, -1), kwargs = {})
#   %unsqueeze_171 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_170, -1), kwargs = {})
#   %mul_49 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %unsqueeze_171), kwargs = {})
#   %unsqueeze_172 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg117_1, -1), kwargs = {})
#   %unsqueeze_173 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_172, -1), kwargs = {})
#   %add_64 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %unsqueeze_173), kwargs = {})
#   return %add_64
triton_poi_fused__native_batch_norm_legit_no_training_35 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_35', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 592896}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_35(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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


# kernel path: /workspace/work/survey/cache/c2/cc2lsr65bfzytsxyahliu4khlsvt4xphfk2upf4ig2qqpriocopt.py
# Topologically Sorted Source Nodes: [x_68, x_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_68 => add_65, add_66, mul_50, mul_51, rsqrt_23, sub_25, unsqueeze_174, unsqueeze_175, unsqueeze_176, unsqueeze_177, unsqueeze_178, unsqueeze_179, unsqueeze_180, unsqueeze_181
#   x_69 => add_67, div_16, exp_16, neg_14
# Graph fragment:
#   %convolution_27 : Tensor "f32[1, 192, 16, 16][49152, 1, 3072, 192]cuda:0" = PlaceHolder[target=convolution_27]
#   %arg119_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg119_1]
#   %arg120_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg120_1]
#   %arg121_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %add_66 : Tensor "f32[1, 192, 16, 16][49152, 1, 3072, 192]cuda:0" = PlaceHolder[target=add_66]
#   %unsqueeze_174 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg119_1, -1), kwargs = {})
#   %unsqueeze_175 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_174, -1), kwargs = {})
#   %sub_25 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_27, %unsqueeze_175), kwargs = {})
#   %add_65 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg120_1, 1e-05), kwargs = {})
#   %rsqrt_23 : Tensor "f32[192][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_65,), kwargs = {})
#   %unsqueeze_176 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_23, -1), kwargs = {})
#   %unsqueeze_177 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_176, -1), kwargs = {})
#   %mul_50 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %unsqueeze_177), kwargs = {})
#   %unsqueeze_178 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg121_1, -1), kwargs = {})
#   %unsqueeze_179 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_178, -1), kwargs = {})
#   %mul_51 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %unsqueeze_179), kwargs = {})
#   %unsqueeze_180 : Tensor "f32[192, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg122_1, -1), kwargs = {})
#   %unsqueeze_181 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_180, -1), kwargs = {})
#   %add_66 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %unsqueeze_181), kwargs = {})
#   %neg_14 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_66,), kwargs = {})
#   %exp_16 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_14,), kwargs = {})
#   %add_67 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_16, 1), kwargs = {})
#   %div_16 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_66, %add_67), kwargs = {})
#   return %add_66,%div_16
triton_poi_fused__native_batch_norm_legit_no_training_silu_36 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_36', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 592896}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_36(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kd/ckde32ge5nwzna6bcu4efxq7ghwb7naktrysc6qbbzisf34mmtbq.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   reshape_4 => view_14
#   x_71 => permute_2
#   x_72 => clone_2, view_15
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 96, 16, 16][24576, 1, 1536, 96]cuda:0" = PlaceHolder[target=convolution_28]
#   %getitem_17 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_17]
#   %buf130 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf130]
#   %arg124_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %arg125_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg125_1]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   return %getitem_17,%buf130,%add_69
triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_37 = async_compile.triton('triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99072}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_37(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 96)
        r0_1 = r0_index // 96
        tmp0 = tl.load(in_ptr0 + (r0_0 + 96*(((r0_1 // 64) % 2)) + 192*((r0_1 % 8)) + 1536*(r0_1 // 128) + 3072*(((r0_1 // 8) % 8))), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 96)
        r0_2 = ((r0_index // 96) % 64)
        r0_3 = r0_index // 6144
        r0_4 = r0_index
        tmp8 = tl.load(in_ptr0 + (r0_0 + 96*((r0_3 % 2)) + 192*((r0_2 % 8)) + 1536*(r0_3 // 2) + 3072*(r0_2 // 8)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp9 = tmp8 - tmp2
        tmp10 = tl.full([1, 1], 24576.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-05, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp15 = tmp9 * tmp14
        tmp17 = tmp15 * tmp16
        tmp19 = tmp17 + tmp18
        tl.store(out_ptr2 + (tl.broadcast_to(r0_4, [XBLOCK, R0_BLOCK])), tmp19, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pf/cpfsbowvqss47wlnasdrfqsa3onweo44budmwfbduyldtxbq56tf.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   qkv_2 => convolution_29
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
# Graph fragment:
#   %buf133 : Tensor "f32[1, 193, 4, 64][49408, 1, 12352, 193]cuda:0" = PlaceHolder[target=buf133]
#   %arg127_1 : Tensor "f32[193][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %prepare_softmax_online_default_6 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%getitem_18, -1), kwargs = {})
#   return %getitem_81,%getitem_82
triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38 = async_compile.triton('triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 64},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 32, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4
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
    tmp0 = tl.load(in_ptr0 + (193*r0_1 + 12352*x0), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [1, 1])
    tmp3 = tmp0 + tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, float("-inf"))
    tmp9 = triton_helpers.fmax2(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tmp4 - tmp9
    tmp11 = libdevice.exp(tmp10)
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp9, xmask)
    tl.store(out_ptr1 + (x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o4/co4mf6xk5qdlcsnploytmnbqa3isuclpgu5xvuwo7xxwrabytlsv.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, context_scores_4, mul_4, context_vector_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   context_scores_4 => div_17, exp_default_6, sub_tensor_6
#   context_vector_2 => sum_6
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   mul_4 => mul_54
#   qkv_2 => convolution_29
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
# Graph fragment:
#   %buf133 : Tensor "f32[1, 193, 4, 64][49408, 1, 12352, 193]cuda:0" = PlaceHolder[target=buf133]
#   %arg127_1 : Tensor "f32[193][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %getitem_81 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_81]
#   %getitem_82 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_82]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %sub_tensor_6 : Tensor "f32[1, 1, 4, 64][256, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_18, %getitem_81), kwargs = {})
#   %exp_default_6 : Tensor "f32[1, 1, 4, 64][256, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_6,), kwargs = {})
#   %div_17 : Tensor "f32[1, 1, 4, 64][256, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_6, %getitem_82), kwargs = {})
#   %mul_54 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_19, %div_17), kwargs = {})
#   %sum_6 : Tensor "f32[1, 96, 4, 1][384, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_54, [-1], True), kwargs = {})
#   return %sum_6
triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39 = async_compile.triton('triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 101760, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 384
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
    x0 = (xindex % 96)
    x1 = xindex // 96
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + x0 + 193*r0_2 + 12352*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (1 + x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (193*r0_2 + 12352*x1), xmask, eviction_policy='evict_last', other=0.0)
    tmp4 = tl.load(in_ptr1 + (0))
    tmp5 = tl.broadcast_to(tmp4, [1, 1])
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp6 = tmp3 + tmp5
    tmp8 = tmp6 - tmp7
    tmp9 = libdevice.exp(tmp8)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp2 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j7/cj73yuj7cggy7wkzjlkinxnf6q2bg4y5eesaobbf6urxphgw6lsq.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
# Source node to ATen node mapping:
#   expand_as_2 => expand_2
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   out_6 => mul_55
#   qkv_2 => convolution_29
#   relu_2 => relu_2
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
# Graph fragment:
#   %buf133 : Tensor "f32[1, 193, 4, 64][49408, 1, 12352, 193]cuda:0" = PlaceHolder[target=buf133]
#   %arg127_1 : Tensor "f32[193][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %sum_6 : Tensor "f32[1, 96, 4, 1][384, 1, 96, 384]cuda:0" = PlaceHolder[target=sum_6]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %relu_2 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_20,), kwargs = {})
#   %expand_2 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_6, [1, 96, 4, 64]), kwargs = {})
#   %mul_55 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_2, %expand_2), kwargs = {})
#   return %mul_55
triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 296832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 96)
    x3 = xindex // 96
    x2 = xindex // 6144
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (97 + x0 + 193*x3), None)
    tmp1 = tl.load(in_ptr1 + (97 + x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0 + 96*x2), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tl.store(out_ptr0 + (x4), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ae/cae5jseqkvkxku5ais3vfrptbomapbbqp5coarl224u3j5cfqz6g.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_2 => expand_2
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   group_norm_6 => add_71, add_72, mul_56, mul_57, rsqrt_25, sub_28, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191, unsqueeze_192, unsqueeze_193, var_mean_6, view_18, view_19
#   out_6 => mul_55
#   out_7 => convolution_30
#   qkv_2 => convolution_29
#   relu_2 => relu_2
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
#   x_73 => add_70
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 96, 16, 16][24576, 1, 1536, 96]cuda:0" = PlaceHolder[target=convolution_28]
#   %buf138 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf138]
#   %arg129_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg129_1]
#   %getitem_22 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_22]
#   %buf140 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf140]
#   %arg130_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg130_1]
#   %arg131_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg131_1]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %relu_2 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_20,), kwargs = {})
#   %expand_2 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_6, [1, 96, 4, 64]), kwargs = {})
#   %mul_55 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_2, %expand_2), kwargs = {})
#   %convolution_30 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_55, %arg128_1, %arg129_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_70 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %convolution_30), kwargs = {})
#   %view_18 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_70, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_18, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_28 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %getitem_22), kwargs = {})
#   %add_71 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_21, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_71,), kwargs = {})
#   %mul_56 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %rsqrt_25), kwargs = {})
#   %view_19 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_56, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_188 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, 0), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_188, 2), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_189, 3), kwargs = {})
#   %mul_57 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %unsqueeze_190), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, 0), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_191, 2), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, 3), kwargs = {})
#   %add_72 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %unsqueeze_193), kwargs = {})
#   return %getitem_22,%buf140,%add_72
triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_41 = async_compile.triton('triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_41', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99456}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_41(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 96)
        r0_1 = r0_index // 96
        r0_4 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0 + 96*(((r0_1 // 64) % 2)) + 192*((r0_1 % 8)) + 1536*(r0_1 // 128) + 3072*(((r0_1 // 8) % 8))), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_4), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 96)
        r0_2 = ((r0_index // 96) % 64)
        r0_3 = r0_index // 6144
        r0_4 = r0_index
        tmp12 = tl.load(in_ptr0 + (r0_0 + 96*((r0_3 % 2)) + 192*((r0_2 % 8)) + 1536*(r0_3 // 2) + 3072*(r0_2 // 8)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_4), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 24576.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_4, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zi/czi527pgeaq7hxliaazovzvlzhuuvkzwf6jq625lfl4yeopb5my3.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74, x_75], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_2 => expand_2
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   group_norm_6 => add_71, add_72, mul_56, mul_57, rsqrt_25, sub_28, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191, unsqueeze_192, unsqueeze_193, var_mean_6, view_18, view_19
#   out_6 => mul_55
#   out_7 => convolution_30
#   qkv_2 => convolution_29
#   relu_2 => relu_2
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
#   x_73 => add_70
#   x_74 => convolution_31
#   x_75 => add_73, div_18, exp_18, neg_15
# Graph fragment:
#   %buf143 : Tensor "f32[1, 192, 4, 64][49152, 1, 12288, 192]cuda:0" = PlaceHolder[target=buf143]
#   %arg133_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg133_1]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %relu_2 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_20,), kwargs = {})
#   %expand_2 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_6, [1, 96, 4, 64]), kwargs = {})
#   %mul_55 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_2, %expand_2), kwargs = {})
#   %convolution_30 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_55, %arg128_1, %arg129_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_70 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %convolution_30), kwargs = {})
#   %view_18 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_70, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_18, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_28 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %getitem_22), kwargs = {})
#   %add_71 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_21, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_71,), kwargs = {})
#   %mul_56 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %rsqrt_25), kwargs = {})
#   %view_19 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_56, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_188 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, 0), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_188, 2), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_189, 3), kwargs = {})
#   %mul_57 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %unsqueeze_190), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, 0), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_191, 2), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, 3), kwargs = {})
#   %add_72 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %unsqueeze_193), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_72, %arg132_1, %arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_15 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_31,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_73 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_31, %add_73), kwargs = {})
#   return %div_18
triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 590592}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 192)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/km/ckmdsb6p3yj6bnfcigdipl3qbnydwlwnwxttqlth4nzajkhmktft.py
# Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74, x_75, x_77, x_78, group_norm_7], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_2 => expand_2
#   group_norm_5 => add_68, add_69, mul_52, mul_53, rsqrt_24, sub_26, unsqueeze_182, unsqueeze_183, unsqueeze_184, unsqueeze_185, unsqueeze_186, unsqueeze_187, var_mean_5, view_16, view_17
#   group_norm_6 => add_71, add_72, mul_56, mul_57, rsqrt_25, sub_28, unsqueeze_188, unsqueeze_189, unsqueeze_190, unsqueeze_191, unsqueeze_192, unsqueeze_193, var_mean_6, view_18, view_19
#   group_norm_7 => add_75, add_76, mul_58, mul_59, rsqrt_26, sub_29, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199, var_mean_7, view_20, view_21
#   out_6 => mul_55
#   out_7 => convolution_30
#   qkv_2 => convolution_29
#   relu_2 => relu_2
#   reshape_4 => view_14
#   split_2 => split_with_sizes_2
#   x_71 => permute_2
#   x_72 => clone_2, view_15
#   x_73 => add_70
#   x_74 => convolution_31
#   x_75 => add_73, div_18, exp_18, neg_15
#   x_77 => convolution_32
#   x_78 => add_74
# Graph fragment:
#   %convolution_28 : Tensor "f32[1, 96, 16, 16][24576, 1, 1536, 96]cuda:0" = PlaceHolder[target=convolution_28]
#   %buf138 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf138]
#   %arg129_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg129_1]
#   %buf145 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf145]
#   %arg135_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg135_1]
#   %add_74 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=add_74]
#   %getitem_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_24]
#   %buf148 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf148]
#   %arg136_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg136_1]
#   %arg137_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg137_1]
#   %view_14 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_28, [1, 96, 8, 2, 8, 2]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 16, 1, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_14, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_15 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_2, [1, 96, 4, 64]), kwargs = {})
#   %view_16 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_15, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_16, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_16, %getitem_17), kwargs = {})
#   %add_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_52 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_24), kwargs = {})
#   %view_17 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_52, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_182 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg124_1, 0), kwargs = {})
#   %unsqueeze_183 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_182, 2), kwargs = {})
#   %unsqueeze_184 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_183, 3), kwargs = {})
#   %mul_53 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, %unsqueeze_184), kwargs = {})
#   %unsqueeze_185 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg125_1, 0), kwargs = {})
#   %unsqueeze_186 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_185, 2), kwargs = {})
#   %unsqueeze_187 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_186, 3), kwargs = {})
#   %add_69 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_53, %unsqueeze_187), kwargs = {})
#   %convolution_29 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_69, %arg126_1, %arg127_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_2 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_29, [1, 96, 96], 1), kwargs = {})
#   %relu_2 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_20,), kwargs = {})
#   %expand_2 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_6, [1, 96, 4, 64]), kwargs = {})
#   %mul_55 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_2, %expand_2), kwargs = {})
#   %convolution_30 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_55, %arg128_1, %arg129_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_70 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_15, %convolution_30), kwargs = {})
#   %view_18 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_70, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_18, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_28 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_18, %getitem_22), kwargs = {})
#   %add_71 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_21, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_71,), kwargs = {})
#   %mul_56 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_28, %rsqrt_25), kwargs = {})
#   %view_19 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_56, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_188 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg130_1, 0), kwargs = {})
#   %unsqueeze_189 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_188, 2), kwargs = {})
#   %unsqueeze_190 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_189, 3), kwargs = {})
#   %mul_57 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_19, %unsqueeze_190), kwargs = {})
#   %unsqueeze_191 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg131_1, 0), kwargs = {})
#   %unsqueeze_192 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_191, 2), kwargs = {})
#   %unsqueeze_193 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_192, 3), kwargs = {})
#   %add_72 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %unsqueeze_193), kwargs = {})
#   %convolution_31 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_72, %arg132_1, %arg133_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_15 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_31,), kwargs = {})
#   %exp_18 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_15,), kwargs = {})
#   %add_73 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_18, 1), kwargs = {})
#   %div_18 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_31, %add_73), kwargs = {})
#   %convolution_32 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_18, %arg134_1, %arg135_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_74 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %convolution_32), kwargs = {})
#   %view_20 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_74, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_20, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_20, %getitem_24), kwargs = {})
#   %add_75 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_23, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_26), kwargs = {})
#   %view_21 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_58, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg136_1, 0), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, 2), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_195, 3), kwargs = {})
#   %mul_59 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_21, %unsqueeze_196), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg137_1, 0), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_197, 2), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, 3), kwargs = {})
#   %add_76 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %unsqueeze_199), kwargs = {})
#   return %add_74,%getitem_24,%buf148,%add_76
triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_43 = async_compile.triton('triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_43', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_43(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 96)
        r0_1 = ((r0_index // 96) % 64)
        r0_2 = r0_index // 6144
        r0_3 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0 + 96*((r0_2 % 2)) + 192*((r0_1 % 8)) + 1536*(r0_2 // 2) + 3072*(r0_1 // 8)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_out_ptr0 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (tl.broadcast_to(r0_3, [XBLOCK, R0_BLOCK])), tmp8, r0_mask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        r0_0 = (r0_index % 96)
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 24576.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_3, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cj/ccjgdodvoe3hztxga6qbhu6o7t4y4oyyd7inx44v4dobgdfb5u5z.py
# Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_3 => expand_3
#   group_norm_7 => add_75, add_76, mul_58, mul_59, rsqrt_26, sub_29, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199, var_mean_7, view_20, view_21
#   group_norm_8 => add_78, add_79, mul_62, mul_63, rsqrt_27, sub_31, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, var_mean_8, view_22, view_23
#   out_10 => convolution_34
#   out_9 => mul_61
#   qkv_3 => convolution_33
#   relu_3 => relu_3
#   split_3 => split_with_sizes_3
#   x_79 => add_77
# Graph fragment:
#   %add_74 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=add_74]
#   %buf156 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf156]
#   %arg141_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %getitem_29 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_29]
#   %buf158 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf158]
#   %arg142_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg142_1]
#   %arg143_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg143_1]
#   %view_20 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_74, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_20, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_20, %getitem_24), kwargs = {})
#   %add_75 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_23, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_26), kwargs = {})
#   %view_21 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_58, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg136_1, 0), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, 2), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_195, 3), kwargs = {})
#   %mul_59 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_21, %unsqueeze_196), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg137_1, 0), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_197, 2), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, 3), kwargs = {})
#   %add_76 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %unsqueeze_199), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_76, %arg138_1, %arg139_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_3 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_33, [1, 96, 96], 1), kwargs = {})
#   %relu_3 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_27,), kwargs = {})
#   %expand_3 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_8, [1, 96, 4, 64]), kwargs = {})
#   %mul_61 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_3, %expand_3), kwargs = {})
#   %convolution_34 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_61, %arg140_1, %arg141_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_77 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %convolution_34), kwargs = {})
#   %view_22 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_77, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_22, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_31 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_22, %getitem_29), kwargs = {})
#   %add_78 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_78,), kwargs = {})
#   %mul_62 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %rsqrt_27), kwargs = {})
#   %view_23 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_62, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg142_1, 0), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, 2), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 3), kwargs = {})
#   %mul_63 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_23, %unsqueeze_202), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg143_1, 0), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_203, 2), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, 3), kwargs = {})
#   %add_79 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %unsqueeze_205), kwargs = {})
#   return %getitem_29,%buf158,%add_79
triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44 = async_compile.triton('triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'r0_': 394368}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 96)
        tmp0 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask, tmp6_weight_next, tmp6_weight)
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
        r0_0 = (r0_index % 96)
        tmp12 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 24576.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xm/cxma2x6kowjja3ahznuckcezi4pqhv3sz7b6jwk4ghxnghe7mqvy.py
# Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8, x_80, x_81, x_83, x_84, group_norm_9], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_3 => expand_3
#   group_norm_7 => add_75, add_76, mul_58, mul_59, rsqrt_26, sub_29, unsqueeze_194, unsqueeze_195, unsqueeze_196, unsqueeze_197, unsqueeze_198, unsqueeze_199, var_mean_7, view_20, view_21
#   group_norm_8 => add_78, add_79, mul_62, mul_63, rsqrt_27, sub_31, unsqueeze_200, unsqueeze_201, unsqueeze_202, unsqueeze_203, unsqueeze_204, unsqueeze_205, var_mean_8, view_22, view_23
#   group_norm_9 => add_82, add_83, mul_64, mul_65, rsqrt_28, sub_32, unsqueeze_206, unsqueeze_207, unsqueeze_208, unsqueeze_209, unsqueeze_210, unsqueeze_211, var_mean_9, view_24, view_25
#   out_10 => convolution_34
#   out_9 => mul_61
#   qkv_3 => convolution_33
#   relu_3 => relu_3
#   split_3 => split_with_sizes_3
#   x_79 => add_77
#   x_80 => convolution_35
#   x_81 => add_80, div_20, exp_20, neg_16
#   x_83 => convolution_36
#   x_84 => add_81
# Graph fragment:
#   %add_74 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=add_74]
#   %buf156 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf156]
#   %arg141_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %buf163 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf163]
#   %arg147_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg147_1]
#   %add_81 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=add_81]
#   %getitem_31 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_31]
#   %buf166 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf166]
#   %arg148_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg148_1]
#   %arg149_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %view_20 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_74, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_20, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_20, %getitem_24), kwargs = {})
#   %add_75 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_23, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_26), kwargs = {})
#   %view_21 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_58, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_194 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg136_1, 0), kwargs = {})
#   %unsqueeze_195 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_194, 2), kwargs = {})
#   %unsqueeze_196 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_195, 3), kwargs = {})
#   %mul_59 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_21, %unsqueeze_196), kwargs = {})
#   %unsqueeze_197 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg137_1, 0), kwargs = {})
#   %unsqueeze_198 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_197, 2), kwargs = {})
#   %unsqueeze_199 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_198, 3), kwargs = {})
#   %add_76 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %unsqueeze_199), kwargs = {})
#   %convolution_33 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_76, %arg138_1, %arg139_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_3 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_33, [1, 96, 96], 1), kwargs = {})
#   %relu_3 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_27,), kwargs = {})
#   %expand_3 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_8, [1, 96, 4, 64]), kwargs = {})
#   %mul_61 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_3, %expand_3), kwargs = {})
#   %convolution_34 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_61, %arg140_1, %arg141_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_77 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %convolution_34), kwargs = {})
#   %view_22 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_77, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_22, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_31 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_22, %getitem_29), kwargs = {})
#   %add_78 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_27 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_78,), kwargs = {})
#   %mul_62 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_31, %rsqrt_27), kwargs = {})
#   %view_23 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_62, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_200 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg142_1, 0), kwargs = {})
#   %unsqueeze_201 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_200, 2), kwargs = {})
#   %unsqueeze_202 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_201, 3), kwargs = {})
#   %mul_63 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_23, %unsqueeze_202), kwargs = {})
#   %unsqueeze_203 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg143_1, 0), kwargs = {})
#   %unsqueeze_204 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_203, 2), kwargs = {})
#   %unsqueeze_205 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_204, 3), kwargs = {})
#   %add_79 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_63, %unsqueeze_205), kwargs = {})
#   %convolution_35 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_79, %arg144_1, %arg145_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_16 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_35,), kwargs = {})
#   %exp_20 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_16,), kwargs = {})
#   %add_80 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_20, 1), kwargs = {})
#   %div_20 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_35, %add_80), kwargs = {})
#   %convolution_36 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_20, %arg146_1, %arg147_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_81 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_77, %convolution_36), kwargs = {})
#   %view_24 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_81, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_24, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_32 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_24, %getitem_31), kwargs = {})
#   %add_82 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_30, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_32, %rsqrt_28), kwargs = {})
#   %view_25 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_64, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_206 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg148_1, 0), kwargs = {})
#   %unsqueeze_207 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_206, 2), kwargs = {})
#   %unsqueeze_208 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_207, 3), kwargs = {})
#   %mul_65 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, %unsqueeze_208), kwargs = {})
#   %unsqueeze_209 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg149_1, 0), kwargs = {})
#   %unsqueeze_210 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_209, 2), kwargs = {})
#   %unsqueeze_211 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_210, 3), kwargs = {})
#   %add_83 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %unsqueeze_211), kwargs = {})
#   return %add_81,%getitem_31,%buf166,%add_83
triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45 = async_compile.triton('triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 99840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 96)
        tmp0 = tl.load(in_out_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp8, r0_mask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 96)
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 24576.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kc/ckcpzwr6k64meka7cpyajgjqiy3ogugia4l5cecwlz6j24kcumyk.py
# Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12, x_92, x_93, x_95, x_96, x_97], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_5 => expand_5
#   group_norm_11 => add_89, add_90, mul_70, mul_71, rsqrt_30, sub_35, unsqueeze_218, unsqueeze_219, unsqueeze_220, unsqueeze_221, unsqueeze_222, unsqueeze_223, var_mean_11, view_28, view_29
#   group_norm_12 => add_92, add_93, mul_74, mul_75, rsqrt_31, sub_37, unsqueeze_224, unsqueeze_225, unsqueeze_226, unsqueeze_227, unsqueeze_228, unsqueeze_229, var_mean_12, view_30, view_31
#   out_15 => mul_73
#   out_16 => convolution_42
#   qkv_5 => convolution_41
#   relu_5 => relu_5
#   split_5 => split_with_sizes_5
#   x_91 => add_91
#   x_92 => convolution_43
#   x_93 => add_94, div_24, exp_24, neg_18
#   x_95 => convolution_44
#   x_96 => add_95
#   x_97 => view_32
# Graph fragment:
#   %add_88 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=add_88]
#   %buf192 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf192]
#   %arg165_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg165_1]
#   %buf199 : Tensor "f32[1, 96, 4, 64][24576, 1, 6144, 96]cuda:0" = PlaceHolder[target=buf199]
#   %arg171_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg171_1]
#   %view_28 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_88, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_28, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_35 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_28, %getitem_38), kwargs = {})
#   %add_89 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_37, 1e-05), kwargs = {})
#   %rsqrt_30 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_89,), kwargs = {})
#   %mul_70 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_35, %rsqrt_30), kwargs = {})
#   %view_29 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_70, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_218 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg160_1, 0), kwargs = {})
#   %unsqueeze_219 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_218, 2), kwargs = {})
#   %unsqueeze_220 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_219, 3), kwargs = {})
#   %mul_71 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_29, %unsqueeze_220), kwargs = {})
#   %unsqueeze_221 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg161_1, 0), kwargs = {})
#   %unsqueeze_222 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_221, 2), kwargs = {})
#   %unsqueeze_223 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_222, 3), kwargs = {})
#   %add_90 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_71, %unsqueeze_223), kwargs = {})
#   %convolution_41 : Tensor "f32[1, 193, 4, 64][49408, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_90, %arg162_1, %arg163_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_5 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_41, [1, 96, 96], 1), kwargs = {})
#   %relu_5 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_41,), kwargs = {})
#   %expand_5 : Tensor "f32[1, 96, 4, 64][384, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_12, [1, 96, 4, 64]), kwargs = {})
#   %mul_73 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_5, %expand_5), kwargs = {})
#   %convolution_42 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_73, %arg164_1, %arg165_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_91 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_88, %convolution_42), kwargs = {})
#   %view_30 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_91, [1, 1, 96, 256]), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_30, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_37 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_30, %getitem_43), kwargs = {})
#   %add_92 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 1e-05), kwargs = {})
#   %rsqrt_31 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_92,), kwargs = {})
#   %mul_74 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_37, %rsqrt_31), kwargs = {})
#   %view_31 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_74, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_224 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg166_1, 0), kwargs = {})
#   %unsqueeze_225 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_224, 2), kwargs = {})
#   %unsqueeze_226 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_225, 3), kwargs = {})
#   %mul_75 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_31, %unsqueeze_226), kwargs = {})
#   %unsqueeze_227 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg167_1, 0), kwargs = {})
#   %unsqueeze_228 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_227, 2), kwargs = {})
#   %unsqueeze_229 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_228, 3), kwargs = {})
#   %add_93 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_75, %unsqueeze_229), kwargs = {})
#   %convolution_43 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_93, %arg168_1, %arg169_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_18 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_43,), kwargs = {})
#   %exp_24 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_18,), kwargs = {})
#   %add_94 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_24, 1), kwargs = {})
#   %div_24 : Tensor "f32[1, 192, 4, 64][49152, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_43, %add_94), kwargs = {})
#   %convolution_44 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_24, %arg170_1, %arg171_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_95 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_91, %convolution_44), kwargs = {})
#   %view_32 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_95, [1, 1, 96, 256]), kwargs = {})
#   return %view_32
triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_46 = async_compile.triton('triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_46', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 196608, 'x': 295680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_46(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 96
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 96*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1 + 96*y0), xmask & ymask)
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 96*y0), xmask & ymask)
    tmp6 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(out_ptr0 + (y0 + 256*x1), tmp8, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ko/ckoo7almb5zu7cfs5q7b6o4u3qv3zws2aa252mdx4src7ocr7hbm.py
# Topologically Sorted Source Nodes: [x_97], Original ATen: [aten.native_group_norm]
# Source node to ATen node mapping:
#   x_97 => var_mean_13
# Graph fragment:
#   %view_32 : Tensor "f32[1, 1, 96, 256][24576, 256, 256, 1]cuda:0" = PlaceHolder[target=view_32]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_32, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_45,%buf202
triton_red_fused_native_group_norm_47 = async_compile.triton('triton_red_fused_native_group_norm_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 32768},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_native_group_norm_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'r0_': 98304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_native_group_norm_47(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 24576
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp2, None)
    tl.store(out_ptr1 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/le/clep6mggg7vhqrl5pwsbexlwhjzk6aoysrsbv7kyeg5fz34xi43w.py
# Topologically Sorted Source Nodes: [x_97, reshape_6, x_98, x_99], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   reshape_6 => view_34
#   x_97 => add_96, add_97, mul_76, mul_77, rsqrt_32, sub_38, unsqueeze_230, unsqueeze_231, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, var_mean_13, view_33
#   x_98 => permute_3
#   x_99 => clone_3
# Graph fragment:
#   %view_32 : Tensor "f32[1, 1, 96, 256][24576, 256, 256, 1]cuda:0" = PlaceHolder[target=view_32]
#   %getitem_45 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_45]
#   %buf202 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf202]
#   %arg172_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg172_1]
#   %arg173_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg173_1]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_32, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_38 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_32, %getitem_45), kwargs = {})
#   %add_96 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_44, 1e-05), kwargs = {})
#   %rsqrt_32 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %mul_76 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %rsqrt_32), kwargs = {})
#   %view_33 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_76, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg172_1, 0), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, 2), kwargs = {})
#   %unsqueeze_232 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_231, 3), kwargs = {})
#   %mul_77 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_33, %unsqueeze_232), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg173_1, 0), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_233, 2), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, 3), kwargs = {})
#   %add_97 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_77, %unsqueeze_235), kwargs = {})
#   %view_34 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_97, [1, 96, 2, 2, 8, 8]), kwargs = {})
#   %permute_3 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 8, 128, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_34, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_3,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_3
triton_poi_fused_clone_native_group_norm_permute_view_48 = async_compile.triton('triton_poi_fused_clone_native_group_norm_permute_view_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_group_norm_permute_view_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 197376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_group_norm_permute_view_48(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 8)
    x2 = ((xindex // 16) % 2)
    x3 = ((xindex // 32) % 8)
    x4 = xindex // 256
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x1 + 8*x3 + 64*x0 + 128*x2 + 256*x4), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp12 = tl.load(in_ptr3 + (x4), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x4), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp2
    tmp6 = tl.full([1], 24576.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.full([1], 1e-05, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = libdevice.rsqrt(tmp9)
    tmp11 = tmp3 * tmp10
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x5), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/u4/cu47qaw3x7oezsucmprslc4f3yxb3qc4mkdelbtr45pko2hdrlz4.py
# Topologically Sorted Source Nodes: [x_97, reshape_6, x_98, x_99, x_100], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   reshape_6 => view_34
#   x_100 => convolution_45
#   x_97 => add_96, add_97, mul_76, mul_77, rsqrt_32, sub_38, unsqueeze_230, unsqueeze_231, unsqueeze_232, unsqueeze_233, unsqueeze_234, unsqueeze_235, var_mean_13, view_33
#   x_98 => permute_3
#   x_99 => clone_3, view_35
# Graph fragment:
#   %clone_3 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0" = PlaceHolder[target=clone_3]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_32, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_38 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_32, %getitem_45), kwargs = {})
#   %add_96 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_44, 1e-05), kwargs = {})
#   %rsqrt_32 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_96,), kwargs = {})
#   %mul_76 : Tensor "f32[1, 1, 96, 256][24576, 24576, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %rsqrt_32), kwargs = {})
#   %view_33 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_76, [1, 96, 4, 64]), kwargs = {})
#   %unsqueeze_230 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg172_1, 0), kwargs = {})
#   %unsqueeze_231 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_230, 2), kwargs = {})
#   %unsqueeze_232 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_231, 3), kwargs = {})
#   %mul_77 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_33, %unsqueeze_232), kwargs = {})
#   %unsqueeze_233 : Tensor "f32[1, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg173_1, 0), kwargs = {})
#   %unsqueeze_234 : Tensor "f32[1, 96, 1][96, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_233, 2), kwargs = {})
#   %unsqueeze_235 : Tensor "f32[1, 96, 1, 1][96, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_234, 3), kwargs = {})
#   %add_97 : Tensor "f32[1, 96, 4, 64][24576, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_77, %unsqueeze_235), kwargs = {})
#   %view_34 : Tensor "f32[1, 96, 2, 2, 8, 8][24576, 256, 128, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_97, [1, 96, 2, 2, 8, 8]), kwargs = {})
#   %permute_3 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 8, 128, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_34, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 96, 8, 2, 8, 2][24576, 256, 32, 16, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_3,), kwargs = {memory_format: torch.contiguous_format})
#   %view_35 : Tensor "f32[1, 96, 16, 16][24576, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_3, [1, 96, 16, 16]), kwargs = {})
#   %convolution_45 : Tensor "f32[1, 192, 16, 16][49152, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_35, %arg174_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf205
triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_49 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_49', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 196608, 'x': 98304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_49(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 96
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
    tl.store(out_ptr0 + (y0 + 96*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s4/cs4ewzvhok2iavfps7rj7lxpksefvcplvcnwcpcjrnpzencxvrdj.py
# Topologically Sorted Source Nodes: [x_103, x_104], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_103 => add_100, add_101, mul_80, mul_81, rsqrt_34, sub_40, unsqueeze_244, unsqueeze_245, unsqueeze_246, unsqueeze_247, unsqueeze_248, unsqueeze_249, unsqueeze_250, unsqueeze_251
#   x_104 => add_102, div_25, exp_25, neg_19
# Graph fragment:
#   %convolution_46 : Tensor "f32[1, 384, 16, 16][98304, 1, 6144, 384]cuda:0" = PlaceHolder[target=convolution_46]
#   %arg180_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %arg181_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg181_1]
#   %arg182_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %add_101 : Tensor "f32[1, 384, 16, 16][98304, 1, 6144, 384]cuda:0" = PlaceHolder[target=add_101]
#   %unsqueeze_244 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg180_1, -1), kwargs = {})
#   %unsqueeze_245 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_244, -1), kwargs = {})
#   %sub_40 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_46, %unsqueeze_245), kwargs = {})
#   %add_100 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg181_1, 1e-05), kwargs = {})
#   %rsqrt_34 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_100,), kwargs = {})
#   %unsqueeze_246 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_34, -1), kwargs = {})
#   %unsqueeze_247 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_246, -1), kwargs = {})
#   %mul_80 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_40, %unsqueeze_247), kwargs = {})
#   %unsqueeze_248 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg182_1, -1), kwargs = {})
#   %unsqueeze_249 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_248, -1), kwargs = {})
#   %mul_81 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_80, %unsqueeze_249), kwargs = {})
#   %unsqueeze_250 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg183_1, -1), kwargs = {})
#   %unsqueeze_251 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_250, -1), kwargs = {})
#   %add_101 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_81, %unsqueeze_251), kwargs = {})
#   %neg_19 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_101,), kwargs = {})
#   %exp_25 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_19,), kwargs = {})
#   %add_102 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_25, 1), kwargs = {})
#   %div_25 : Tensor "f32[1, 384, 16, 16][98304, 256, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_101, %add_102), kwargs = {})
#   return %add_101,%div_25
triton_poi_fused__native_batch_norm_legit_no_training_silu_50 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_50', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_50', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1185792}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_50(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 384)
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


# kernel path: /workspace/work/survey/cache/de/cdecfroinaeolppw45ee4jb6p4wswr26c6hsvlp3ljmq7tpp7t3b.py
# Topologically Sorted Source Nodes: [x_106, x_107], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_106 => add_103, add_104, mul_82, mul_83, rsqrt_35, sub_41, unsqueeze_252, unsqueeze_253, unsqueeze_254, unsqueeze_255, unsqueeze_256, unsqueeze_257, unsqueeze_258, unsqueeze_259
#   x_107 => add_105, div_26, exp_26, neg_20
# Graph fragment:
#   %convolution_47 : Tensor "f32[1, 384, 8, 8][24576, 1, 3072, 384]cuda:0" = PlaceHolder[target=convolution_47]
#   %arg185_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg185_1]
#   %arg186_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg186_1]
#   %arg187_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg187_1]
#   %arg188_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg188_1]
#   %add_104 : Tensor "f32[1, 384, 8, 8][24576, 1, 3072, 384]cuda:0" = PlaceHolder[target=add_104]
#   %unsqueeze_252 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg185_1, -1), kwargs = {})
#   %unsqueeze_253 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_252, -1), kwargs = {})
#   %sub_41 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_47, %unsqueeze_253), kwargs = {})
#   %add_103 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg186_1, 1e-05), kwargs = {})
#   %rsqrt_35 : Tensor "f32[384][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_103,), kwargs = {})
#   %unsqueeze_254 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_35, -1), kwargs = {})
#   %unsqueeze_255 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_254, -1), kwargs = {})
#   %mul_82 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %unsqueeze_255), kwargs = {})
#   %unsqueeze_256 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg187_1, -1), kwargs = {})
#   %unsqueeze_257 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_256, -1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %unsqueeze_257), kwargs = {})
#   %unsqueeze_258 : Tensor "f32[384, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg188_1, -1), kwargs = {})
#   %unsqueeze_259 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_258, -1), kwargs = {})
#   %add_104 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %unsqueeze_259), kwargs = {})
#   %neg_20 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_104,), kwargs = {})
#   %exp_26 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_20,), kwargs = {})
#   %add_105 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_26, 1), kwargs = {})
#   %div_26 : Tensor "f32[1, 384, 8, 8][24576, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_104, %add_105), kwargs = {})
#   return %add_104,%div_26
triton_poi_fused__native_batch_norm_legit_no_training_silu_51 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_51', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_51', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 301056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_51(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 24576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 384)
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


# kernel path: /workspace/work/survey/cache/3i/c3i6oa5hkthkuy3cp26on2oixzgmmkweclhtjtn3uq2u76y5qxwc.py
# Topologically Sorted Source Nodes: [x_109], Original ATen: [aten._native_batch_norm_legit_no_training]
# Source node to ATen node mapping:
#   x_109 => add_106, add_107, mul_84, mul_85, rsqrt_36, sub_42, unsqueeze_260, unsqueeze_261, unsqueeze_262, unsqueeze_263, unsqueeze_264, unsqueeze_265, unsqueeze_266, unsqueeze_267
# Graph fragment:
#   %convolution_48 : Tensor "f32[1, 256, 8, 8][16384, 1, 2048, 256]cuda:0" = PlaceHolder[target=convolution_48]
#   %arg190_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg190_1]
#   %arg191_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg191_1]
#   %arg192_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg192_1]
#   %arg193_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg193_1]
#   %unsqueeze_260 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg190_1, -1), kwargs = {})
#   %unsqueeze_261 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_260, -1), kwargs = {})
#   %sub_42 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_48, %unsqueeze_261), kwargs = {})
#   %add_106 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg191_1, 1e-05), kwargs = {})
#   %rsqrt_36 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_106,), kwargs = {})
#   %unsqueeze_262 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_36, -1), kwargs = {})
#   %unsqueeze_263 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_262, -1), kwargs = {})
#   %mul_84 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %unsqueeze_263), kwargs = {})
#   %unsqueeze_264 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg192_1, -1), kwargs = {})
#   %unsqueeze_265 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_264, -1), kwargs = {})
#   %mul_85 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %unsqueeze_265), kwargs = {})
#   %unsqueeze_266 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg193_1, -1), kwargs = {})
#   %unsqueeze_267 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_266, -1), kwargs = {})
#   %add_107 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %unsqueeze_267), kwargs = {})
#   return %add_107
triton_poi_fused__native_batch_norm_legit_no_training_52 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 200704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_52(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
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
    tl.store(in_out_ptr0 + (x2), tmp11, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sv/csvwxelan3ojmtkt2cxcevd7q3i6bfd43aiahrsaqkwtpoipcnnd.py
# Topologically Sorted Source Nodes: [x_111, x_112], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
# Source node to ATen node mapping:
#   x_111 => add_108, add_109, mul_86, mul_87, rsqrt_37, sub_43, unsqueeze_268, unsqueeze_269, unsqueeze_270, unsqueeze_271, unsqueeze_272, unsqueeze_273, unsqueeze_274, unsqueeze_275
#   x_112 => add_110, div_27, exp_27, neg_21
# Graph fragment:
#   %convolution_49 : Tensor "f32[1, 256, 8, 8][16384, 1, 2048, 256]cuda:0" = PlaceHolder[target=convolution_49]
#   %arg195_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg195_1]
#   %arg196_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg196_1]
#   %arg197_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg197_1]
#   %arg198_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg198_1]
#   %add_109 : Tensor "f32[1, 256, 8, 8][16384, 1, 2048, 256]cuda:0" = PlaceHolder[target=add_109]
#   %unsqueeze_268 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg195_1, -1), kwargs = {})
#   %unsqueeze_269 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_268, -1), kwargs = {})
#   %sub_43 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_49, %unsqueeze_269), kwargs = {})
#   %add_108 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg196_1, 1e-05), kwargs = {})
#   %rsqrt_37 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_108,), kwargs = {})
#   %unsqueeze_270 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_37, -1), kwargs = {})
#   %unsqueeze_271 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_270, -1), kwargs = {})
#   %mul_86 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_43, %unsqueeze_271), kwargs = {})
#   %unsqueeze_272 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg197_1, -1), kwargs = {})
#   %unsqueeze_273 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_272, -1), kwargs = {})
#   %mul_87 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %unsqueeze_273), kwargs = {})
#   %unsqueeze_274 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg198_1, -1), kwargs = {})
#   %unsqueeze_275 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_274, -1), kwargs = {})
#   %add_109 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %unsqueeze_275), kwargs = {})
#   %neg_21 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%add_109,), kwargs = {})
#   %exp_27 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_21,), kwargs = {})
#   %add_110 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_27, 1), kwargs = {})
#   %div_27 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%add_109, %add_110), kwargs = {})
#   return %add_109,%div_27
triton_poi_fused__native_batch_norm_legit_no_training_silu_53 = async_compile.triton('triton_poi_fused__native_batch_norm_legit_no_training_silu_53', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__native_batch_norm_legit_no_training_silu_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 200704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__native_batch_norm_legit_no_training_silu_53(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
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
    tmp12 = -tmp11
    tmp13 = libdevice.exp(tmp12)
    tmp14 = tl.full([1], 1.0, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = (tmp11 / tmp15)
    tl.store(in_out_ptr0 + (x2), tmp16, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bw/cbwxqyreddfcrfapdfqmnaoxwob4kt2fptttwxbgp7ks7uubnlzg.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
# Source node to ATen node mapping:
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   reshape_8 => view_36
#   x_114 => permute_4
#   x_115 => clone_4, view_37
# Graph fragment:
#   %convolution_50 : Tensor "f32[1, 128, 8, 8][8192, 1, 1024, 128]cuda:0" = PlaceHolder[target=convolution_50]
#   %getitem_47 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_47]
#   %buf221 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf221]
#   %arg200_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg200_1]
#   %arg201_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg201_1]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   return %getitem_47,%buf221,%add_112
triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_54 = async_compile.triton('triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_54', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_54', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1024}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_54(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 128)
        r0_1 = r0_index // 128
        tmp0 = tl.load(in_ptr0 + (r0_0 + 128*(((r0_1 // 16) % 2)) + 256*((r0_1 % 4)) + 1024*(r0_1 // 32) + 2048*(((r0_1 // 4) % 4))), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 128)
        r0_2 = ((r0_index // 128) % 16)
        r0_3 = r0_index // 2048
        r0_4 = r0_index
        tmp8 = tl.load(in_ptr0 + (r0_0 + 128*((r0_3 % 2)) + 256*((r0_2 % 4)) + 1024*(r0_3 // 2) + 2048*(r0_2 // 4)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp16 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp18 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp9 = tmp8 - tmp2
        tmp10 = tl.full([1, 1], 8192.0, tl.float32)
        tmp11 = (tmp6 / tmp10)
        tmp12 = tl.full([1, 1], 1e-05, tl.float32)
        tmp13 = tmp11 + tmp12
        tmp14 = libdevice.rsqrt(tmp13)
        tmp15 = tmp9 * tmp14
        tmp17 = tmp15 * tmp16
        tmp19 = tmp17 + tmp18
        tl.store(out_ptr2 + (tl.broadcast_to(r0_4, [XBLOCK, R0_BLOCK])), tmp19, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vd/cvdumtus6zmdpbs5sb5ueoa3xkpr75oz23lhxmqfbbiyzv6skttt.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
# Source node to ATen node mapping:
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   qkv_6 => convolution_51
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
# Graph fragment:
#   %buf224 : Tensor "f32[1, 257, 4, 16][16448, 1, 4112, 257]cuda:0" = PlaceHolder[target=buf224]
#   %arg203_1 : Tensor "f32[257][1]cuda:0" = PlaceHolder[target=arg203_1]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %prepare_softmax_online_default_2 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%getitem_48, -1), kwargs = {})
#   return %getitem_73,%getitem_74
triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55 = async_compile.triton('triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 32, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55(in_ptr0, in_ptr1, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (257*r0_1 + 4112*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [1, 1])
    tmp3 = tmp0 + tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, float("-inf"))
    tmp9 = triton_helpers.fmax2(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tmp4 - tmp9
    tmp11 = libdevice.exp(tmp10)
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp9, xmask)
    tl.store(out_ptr1 + (x0), tmp15, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lc/clcmtmztixcjlczyxs5umi2ww6za2hcdxr2acjpbg6pghgi42ndh.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, context_scores_12, mul_12, context_vector_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
# Source node to ATen node mapping:
#   context_scores_12 => div_28, exp_default_2, sub_tensor_2
#   context_vector_6 => sum_14
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   mul_12 => mul_90
#   qkv_6 => convolution_51
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
# Graph fragment:
#   %buf224 : Tensor "f32[1, 257, 4, 16][16448, 1, 4112, 257]cuda:0" = PlaceHolder[target=buf224]
#   %arg203_1 : Tensor "f32[257][1]cuda:0" = PlaceHolder[target=arg203_1]
#   %getitem_73 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_73]
#   %getitem_74 : Tensor "f32[1, 1, 4, 1][4, 4, 1, 4]cuda:0" = PlaceHolder[target=getitem_74]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %sub_tensor_2 : Tensor "f32[1, 1, 4, 16][64, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%getitem_48, %getitem_73), kwargs = {})
#   %exp_default_2 : Tensor "f32[1, 1, 4, 16][64, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_2,), kwargs = {})
#   %div_28 : Tensor "f32[1, 1, 4, 16][64, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_2, %getitem_74), kwargs = {})
#   %mul_90 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_49, %div_28), kwargs = {})
#   %sum_14 : Tensor "f32[1, 128, 4, 1][512, 4, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%mul_90, [-1], True), kwargs = {})
#   return %sum_14
triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56 = async_compile.triton('triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 512, 'r0_': 16},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 37376, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 512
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
    r0_2 = r0_index
    x0 = (xindex % 128)
    x1 = xindex // 128
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (1 + x0 + 257*r0_2 + 4112*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.load(in_ptr1 + (1 + x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr0 + (257*r0_2 + 4112*x1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp4 = tl.load(in_ptr1 + (0))
    tmp5 = tl.broadcast_to(tmp4, [1, 1])
    tmp7 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp6 = tmp3 + tmp5
    tmp8 = tmp6 - tmp7
    tmp9 = libdevice.exp(tmp8)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp2 * tmp11
    tmp13 = tl.broadcast_to(tmp12, [XBLOCK, R0_BLOCK])
    tmp15 = tl.where(r0_mask & xmask, tmp13, 0)
    tmp16 = tl.sum(tmp15, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x3), tmp16, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mv/cmvgxdytprlf3kc7dfacguz6fyicssmry44pmqpqh3wpyoq5tsvw.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
# Source node to ATen node mapping:
#   expand_as_6 => expand_6
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   out_18 => mul_91
#   qkv_6 => convolution_51
#   relu_6 => relu_6
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
# Graph fragment:
#   %buf224 : Tensor "f32[1, 257, 4, 16][16448, 1, 4112, 257]cuda:0" = PlaceHolder[target=buf224]
#   %arg203_1 : Tensor "f32[257][1]cuda:0" = PlaceHolder[target=arg203_1]
#   %sum_14 : Tensor "f32[1, 128, 4, 1][512, 1, 128, 512]cuda:0" = PlaceHolder[target=sum_14]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %relu_6 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_50,), kwargs = {})
#   %expand_6 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_14, [1, 128, 4, 16]), kwargs = {})
#   %mul_91 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_6, %expand_6), kwargs = {})
#   return %mul_91
triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 100864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57(in_ptr0, in_ptr1, in_ptr2, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 128)
    x3 = xindex // 128
    x2 = xindex // 2048
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (129 + x0 + 257*x3), None)
    tmp1 = tl.load(in_ptr1 + (129 + x0), None, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr2 + (x0 + 128*x2), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0, tl.int32)
    tmp4 = tl.maximum(tmp3, tmp2, tl.PropagateNan.ALL)
    tmp6 = tmp4 * tmp5
    tl.store(out_ptr0 + (x4), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qw/cqwceh4nat3q6v7nns72bfpbpkvex4rdij4bppx5qmvqeracbzyq.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_6 => expand_6
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   group_norm_15 => add_114, add_115, mul_92, mul_93, rsqrt_39, sub_46, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287, var_mean_15, view_40, view_41
#   out_18 => mul_91
#   out_19 => convolution_52
#   qkv_6 => convolution_51
#   relu_6 => relu_6
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
#   x_116 => add_113
# Graph fragment:
#   %convolution_50 : Tensor "f32[1, 128, 8, 8][8192, 1, 1024, 128]cuda:0" = PlaceHolder[target=convolution_50]
#   %buf229 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf229]
#   %arg205_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %getitem_52 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_52]
#   %buf231 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf231]
#   %arg206_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg206_1]
#   %arg207_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg207_1]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %relu_6 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_50,), kwargs = {})
#   %expand_6 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_14, [1, 128, 4, 16]), kwargs = {})
#   %mul_91 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_6, %expand_6), kwargs = {})
#   %convolution_52 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_91, %arg204_1, %arg205_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_113 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_37, %convolution_52), kwargs = {})
#   %view_40 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_113, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_40, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_46 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_40, %getitem_52), kwargs = {})
#   %add_114 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_51, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_114,), kwargs = {})
#   %mul_92 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %rsqrt_39), kwargs = {})
#   %view_41 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_92, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg206_1, 0), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, 2), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_283, 3), kwargs = {})
#   %mul_93 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_41, %unsqueeze_284), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, 0), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_285, 2), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, 3), kwargs = {})
#   %add_115 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_287), kwargs = {})
#   return %getitem_52,%buf231,%add_115
triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_58 = async_compile.triton('triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_58', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_58', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1536}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_58(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 128)
        r0_1 = r0_index // 128
        r0_4 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0 + 128*(((r0_1 // 16) % 2)) + 256*((r0_1 % 4)) + 1024*(r0_1 // 32) + 2048*(((r0_1 // 4) % 4))), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_4), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask, tmp6_weight_next, tmp6_weight)
    tmp7, tmp8, tmp9 = triton_helpers.welford(tmp6_mean, tmp6_m2, tmp6_weight, 1)
    tmp6 = tmp7[:, None]
    tmp10 = tmp8[:, None]
    tmp11 = tmp9[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 128)
        r0_2 = ((r0_index // 128) % 16)
        r0_3 = r0_index // 2048
        r0_4 = r0_index
        tmp12 = tl.load(in_ptr0 + (r0_0 + 128*((r0_3 % 2)) + 256*((r0_2 % 4)) + 1024*(r0_3 // 2) + 2048*(r0_2 // 4)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_4), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 8192.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_4, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sc/cscz2uifomcexttencyeas5es4amdmyemszppeumojkulmzbahq4.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117, x_118], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_6 => expand_6
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   group_norm_15 => add_114, add_115, mul_92, mul_93, rsqrt_39, sub_46, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287, var_mean_15, view_40, view_41
#   out_18 => mul_91
#   out_19 => convolution_52
#   qkv_6 => convolution_51
#   relu_6 => relu_6
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
#   x_116 => add_113
#   x_117 => convolution_53
#   x_118 => add_116, div_29, exp_29, neg_22
# Graph fragment:
#   %buf234 : Tensor "f32[1, 256, 4, 16][16384, 1, 4096, 256]cuda:0" = PlaceHolder[target=buf234]
#   %arg209_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg209_1]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %relu_6 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_50,), kwargs = {})
#   %expand_6 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_14, [1, 128, 4, 16]), kwargs = {})
#   %mul_91 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_6, %expand_6), kwargs = {})
#   %convolution_52 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_91, %arg204_1, %arg205_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_113 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_37, %convolution_52), kwargs = {})
#   %view_40 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_113, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_40, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_46 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_40, %getitem_52), kwargs = {})
#   %add_114 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_51, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_114,), kwargs = {})
#   %mul_92 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %rsqrt_39), kwargs = {})
#   %view_41 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_92, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg206_1, 0), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, 2), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_283, 3), kwargs = {})
#   %mul_93 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_41, %unsqueeze_284), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, 0), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_285, 2), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, 3), kwargs = {})
#   %add_115 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_287), kwargs = {})
#   %convolution_53 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_115, %arg208_1, %arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_22 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_53,), kwargs = {})
#   %exp_29 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_22,), kwargs = {})
#   %add_116 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_29, 1), kwargs = {})
#   %div_29 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_53, %add_116), kwargs = {})
#   return %div_29
triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59 = async_compile.triton('triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 197632}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 16384
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 256)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = -tmp2
    tmp4 = libdevice.exp(tmp3)
    tmp5 = tl.full([1], 1.0, tl.float32)
    tmp6 = tmp4 + tmp5
    tmp7 = (tmp2 / tmp6)
    tl.store(in_out_ptr0 + (x2), tmp7, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wf/cwffkiff7bsqzfasdpvlxidk6gcn7owrqlx5bgfb72n5n4ne7vq3.py
# Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117, x_118, x_120, x_121, group_norm_16], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_6 => expand_6
#   group_norm_14 => add_111, add_112, mul_88, mul_89, rsqrt_38, sub_44, unsqueeze_276, unsqueeze_277, unsqueeze_278, unsqueeze_279, unsqueeze_280, unsqueeze_281, var_mean_14, view_38, view_39
#   group_norm_15 => add_114, add_115, mul_92, mul_93, rsqrt_39, sub_46, unsqueeze_282, unsqueeze_283, unsqueeze_284, unsqueeze_285, unsqueeze_286, unsqueeze_287, var_mean_15, view_40, view_41
#   group_norm_16 => add_118, add_119, mul_94, mul_95, rsqrt_40, sub_47, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, var_mean_16, view_42, view_43
#   out_18 => mul_91
#   out_19 => convolution_52
#   qkv_6 => convolution_51
#   relu_6 => relu_6
#   reshape_8 => view_36
#   split_6 => split_with_sizes_6
#   x_114 => permute_4
#   x_115 => clone_4, view_37
#   x_116 => add_113
#   x_117 => convolution_53
#   x_118 => add_116, div_29, exp_29, neg_22
#   x_120 => convolution_54
#   x_121 => add_117
# Graph fragment:
#   %convolution_50 : Tensor "f32[1, 128, 8, 8][8192, 1, 1024, 128]cuda:0" = PlaceHolder[target=convolution_50]
#   %buf229 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf229]
#   %arg205_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg205_1]
#   %buf236 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf236]
#   %arg211_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg211_1]
#   %add_117 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_117]
#   %getitem_54 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_54]
#   %buf239 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf239]
#   %arg212_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg212_1]
#   %arg213_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg213_1]
#   %view_36 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_50, [1, 128, 4, 2, 4, 2]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 8, 1, 16, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_36, [0, 1, 3, 5, 2, 4]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_4,), kwargs = {memory_format: torch.contiguous_format})
#   %view_37 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_4, [1, 128, 4, 16]), kwargs = {})
#   %view_38 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_37, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_38, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_38, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_38 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_44, %rsqrt_38), kwargs = {})
#   %view_39 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_88, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_276 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg200_1, 0), kwargs = {})
#   %unsqueeze_277 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_276, 2), kwargs = {})
#   %unsqueeze_278 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_277, 3), kwargs = {})
#   %mul_89 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_39, %unsqueeze_278), kwargs = {})
#   %unsqueeze_279 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg201_1, 0), kwargs = {})
#   %unsqueeze_280 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_279, 2), kwargs = {})
#   %unsqueeze_281 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_280, 3), kwargs = {})
#   %add_112 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %unsqueeze_281), kwargs = {})
#   %convolution_51 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_112, %arg202_1, %arg203_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_6 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_51, [1, 128, 128], 1), kwargs = {})
#   %relu_6 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_50,), kwargs = {})
#   %expand_6 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_14, [1, 128, 4, 16]), kwargs = {})
#   %mul_91 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_6, %expand_6), kwargs = {})
#   %convolution_52 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_91, %arg204_1, %arg205_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_113 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_37, %convolution_52), kwargs = {})
#   %view_40 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_113, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_40, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_46 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_40, %getitem_52), kwargs = {})
#   %add_114 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_51, 1e-05), kwargs = {})
#   %rsqrt_39 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_114,), kwargs = {})
#   %mul_92 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_46, %rsqrt_39), kwargs = {})
#   %view_41 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_92, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_282 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg206_1, 0), kwargs = {})
#   %unsqueeze_283 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_282, 2), kwargs = {})
#   %unsqueeze_284 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_283, 3), kwargs = {})
#   %mul_93 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_41, %unsqueeze_284), kwargs = {})
#   %unsqueeze_285 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg207_1, 0), kwargs = {})
#   %unsqueeze_286 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_285, 2), kwargs = {})
#   %unsqueeze_287 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_286, 3), kwargs = {})
#   %add_115 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_93, %unsqueeze_287), kwargs = {})
#   %convolution_53 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_115, %arg208_1, %arg209_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_22 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_53,), kwargs = {})
#   %exp_29 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_22,), kwargs = {})
#   %add_116 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_29, 1), kwargs = {})
#   %div_29 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_53, %add_116), kwargs = {})
#   %convolution_54 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_29, %arg210_1, %arg211_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_117 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_113, %convolution_54), kwargs = {})
#   %view_42 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_117, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_42, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_47 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_42, %getitem_54), kwargs = {})
#   %add_118 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_53, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
#   %mul_94 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %rsqrt_40), kwargs = {})
#   %view_43 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_94, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_288 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, 0), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, 2), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_289, 3), kwargs = {})
#   %mul_95 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_43, %unsqueeze_290), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg213_1, 0), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_291, 2), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, 3), kwargs = {})
#   %add_119 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %unsqueeze_293), kwargs = {})
#   return %add_117,%getitem_54,%buf239,%add_119
triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_60 = async_compile.triton('triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_60', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_60', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 34816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_60(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = (r0_index % 128)
        r0_1 = ((r0_index // 128) % 16)
        r0_2 = r0_index // 2048
        r0_3 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0 + 128*((r0_2 % 2)) + 256*((r0_1 % 4)) + 1024*(r0_2 // 2) + 2048*(r0_1 // 4)), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_out_ptr0 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (tl.broadcast_to(r0_3, [XBLOCK, R0_BLOCK])), tmp8, r0_mask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_3 = r0_index
        r0_0 = (r0_index % 128)
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_3), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 8192.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_3, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cs/ccsvqnb3vn4a74hqy7asjivr2j4alzixg5rhavjivibo7dri2yyu.py
# Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
# Source node to ATen node mapping:
#   expand_as_7 => expand_7
#   group_norm_16 => add_118, add_119, mul_94, mul_95, rsqrt_40, sub_47, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, var_mean_16, view_42, view_43
#   group_norm_17 => add_121, add_122, mul_98, mul_99, rsqrt_41, sub_49, unsqueeze_294, unsqueeze_295, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, var_mean_17, view_44, view_45
#   out_21 => mul_97
#   out_22 => convolution_56
#   qkv_7 => convolution_55
#   relu_7 => relu_7
#   split_7 => split_with_sizes_7
#   x_122 => add_120
# Graph fragment:
#   %add_117 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_117]
#   %buf247 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf247]
#   %arg217_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %getitem_59 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_59]
#   %buf249 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf249]
#   %arg218_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg218_1]
#   %arg219_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg219_1]
#   %view_42 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_117, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_42, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_47 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_42, %getitem_54), kwargs = {})
#   %add_118 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_53, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
#   %mul_94 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %rsqrt_40), kwargs = {})
#   %view_43 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_94, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_288 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, 0), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, 2), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_289, 3), kwargs = {})
#   %mul_95 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_43, %unsqueeze_290), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg213_1, 0), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_291, 2), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, 3), kwargs = {})
#   %add_119 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %unsqueeze_293), kwargs = {})
#   %convolution_55 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_119, %arg214_1, %arg215_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_7 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_55, [1, 128, 128], 1), kwargs = {})
#   %relu_7 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_57,), kwargs = {})
#   %expand_7 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_16, [1, 128, 4, 16]), kwargs = {})
#   %mul_97 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_7, %expand_7), kwargs = {})
#   %convolution_56 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_97, %arg216_1, %arg217_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_120 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_117, %convolution_56), kwargs = {})
#   %view_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_120, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_44, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_49 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_44, %getitem_59), kwargs = {})
#   %add_121 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_58, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %mul_98 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %rsqrt_41), kwargs = {})
#   %view_45 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_98, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_294 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, 0), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_294, 2), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_295, 3), kwargs = {})
#   %mul_99 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_45, %unsqueeze_296), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, 0), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_297, 2), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, 3), kwargs = {})
#   %add_122 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %unsqueeze_299), kwargs = {})
#   return %getitem_59,%buf249,%add_122
triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61 = async_compile.triton('triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'r0_': 132608}, 'add_persistent_rblock': True, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 128)
        tmp0 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask, tmp6_weight_next, tmp6_weight)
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
        r0_0 = (r0_index % 128)
        tmp12 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 8192.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2l/c2lx3aqai44sro22jx2i2uf5ur65vea74gtkiwm5cxfhh5jkstmi.py
# Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17, x_123, x_124, x_126, x_127, group_norm_18], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_7 => expand_7
#   group_norm_16 => add_118, add_119, mul_94, mul_95, rsqrt_40, sub_47, unsqueeze_288, unsqueeze_289, unsqueeze_290, unsqueeze_291, unsqueeze_292, unsqueeze_293, var_mean_16, view_42, view_43
#   group_norm_17 => add_121, add_122, mul_98, mul_99, rsqrt_41, sub_49, unsqueeze_294, unsqueeze_295, unsqueeze_296, unsqueeze_297, unsqueeze_298, unsqueeze_299, var_mean_17, view_44, view_45
#   group_norm_18 => add_125, add_126, mul_100, mul_101, rsqrt_42, sub_50, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303, unsqueeze_304, unsqueeze_305, var_mean_18, view_46, view_47
#   out_21 => mul_97
#   out_22 => convolution_56
#   qkv_7 => convolution_55
#   relu_7 => relu_7
#   split_7 => split_with_sizes_7
#   x_122 => add_120
#   x_123 => convolution_57
#   x_124 => add_123, div_31, exp_31, neg_23
#   x_126 => convolution_58
#   x_127 => add_124
# Graph fragment:
#   %add_117 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_117]
#   %buf247 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf247]
#   %arg217_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg217_1]
#   %buf254 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf254]
#   %arg223_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg223_1]
#   %add_124 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_124]
#   %getitem_61 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_61]
#   %buf257 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf257]
#   %arg224_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg224_1]
#   %arg225_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg225_1]
#   %view_42 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_117, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_42, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_47 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_42, %getitem_54), kwargs = {})
#   %add_118 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_53, 1e-05), kwargs = {})
#   %rsqrt_40 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_118,), kwargs = {})
#   %mul_94 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_47, %rsqrt_40), kwargs = {})
#   %view_43 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_94, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_288 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg212_1, 0), kwargs = {})
#   %unsqueeze_289 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_288, 2), kwargs = {})
#   %unsqueeze_290 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_289, 3), kwargs = {})
#   %mul_95 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_43, %unsqueeze_290), kwargs = {})
#   %unsqueeze_291 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg213_1, 0), kwargs = {})
#   %unsqueeze_292 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_291, 2), kwargs = {})
#   %unsqueeze_293 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_292, 3), kwargs = {})
#   %add_119 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %unsqueeze_293), kwargs = {})
#   %convolution_55 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_119, %arg214_1, %arg215_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_7 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_55, [1, 128, 128], 1), kwargs = {})
#   %relu_7 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_57,), kwargs = {})
#   %expand_7 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_16, [1, 128, 4, 16]), kwargs = {})
#   %mul_97 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_7, %expand_7), kwargs = {})
#   %convolution_56 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_97, %arg216_1, %arg217_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_120 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_117, %convolution_56), kwargs = {})
#   %view_44 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_120, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_44, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_49 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_44, %getitem_59), kwargs = {})
#   %add_121 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_58, 1e-05), kwargs = {})
#   %rsqrt_41 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %mul_98 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_49, %rsqrt_41), kwargs = {})
#   %view_45 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_98, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_294 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg218_1, 0), kwargs = {})
#   %unsqueeze_295 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_294, 2), kwargs = {})
#   %unsqueeze_296 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_295, 3), kwargs = {})
#   %mul_99 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_45, %unsqueeze_296), kwargs = {})
#   %unsqueeze_297 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg219_1, 0), kwargs = {})
#   %unsqueeze_298 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_297, 2), kwargs = {})
#   %unsqueeze_299 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_298, 3), kwargs = {})
#   %add_122 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %unsqueeze_299), kwargs = {})
#   %convolution_57 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_122, %arg220_1, %arg221_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_23 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_57,), kwargs = {})
#   %exp_31 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_23,), kwargs = {})
#   %add_123 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_31, 1), kwargs = {})
#   %div_31 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_57, %add_123), kwargs = {})
#   %convolution_58 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_31, %arg222_1, %arg223_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_124 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_120, %convolution_58), kwargs = {})
#   %view_46 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_124, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_46, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_50 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_46, %getitem_61), kwargs = {})
#   %add_125 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_60, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_125,), kwargs = {})
#   %mul_100 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_50, %rsqrt_42), kwargs = {})
#   %view_47 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_100, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg224_1, 0), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, 2), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_301, 3), kwargs = {})
#   %mul_101 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_47, %unsqueeze_302), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, 0), kwargs = {})
#   %unsqueeze_304 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_303, 2), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, 3), kwargs = {})
#   %add_126 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_305), kwargs = {})
#   return %add_124,%getitem_61,%buf257,%add_126
triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_62 = async_compile.triton('triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_62', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_62', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 34816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_62(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 128)
        tmp0 = tl.load(in_out_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp2 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp6 = tl.load(in_ptr3 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp8, r0_mask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        r0_0 = (r0_index % 128)
        tl.debug_barrier()
        tmp16 = tl.load(in_out_ptr0 + (r0_2), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr4 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr5 + (r0_0), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp17 = tmp16 - tmp10
        tmp18 = tl.full([1, 1], 8192.0, tl.float32)
        tmp19 = (tmp14 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (tl.broadcast_to(r0_2, [XBLOCK, R0_BLOCK])), tmp27, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7q/c7q5d3ja5pffouhxwywcmb5zcrwiucs2pxkbk2x2hwm7nuuehsz2.py
# Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19, x_129, x_130, x_132, x_133, x_134], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
# Source node to ATen node mapping:
#   expand_as_8 => expand_8
#   group_norm_18 => add_125, add_126, mul_100, mul_101, rsqrt_42, sub_50, unsqueeze_300, unsqueeze_301, unsqueeze_302, unsqueeze_303, unsqueeze_304, unsqueeze_305, var_mean_18, view_46, view_47
#   group_norm_19 => add_128, add_129, mul_104, mul_105, rsqrt_43, sub_52, unsqueeze_306, unsqueeze_307, unsqueeze_308, unsqueeze_309, unsqueeze_310, unsqueeze_311, var_mean_19, view_48, view_49
#   out_24 => mul_103
#   out_25 => convolution_60
#   qkv_8 => convolution_59
#   relu_8 => relu_8
#   split_8 => split_with_sizes_8
#   x_128 => add_127
#   x_129 => convolution_61
#   x_130 => add_130, div_33, exp_33, neg_24
#   x_132 => convolution_62
#   x_133 => add_131
#   x_134 => view_50
# Graph fragment:
#   %add_124 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=add_124]
#   %buf265 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf265]
#   %arg229_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg229_1]
#   %buf272 : Tensor "f32[1, 128, 4, 16][8192, 1, 2048, 128]cuda:0" = PlaceHolder[target=buf272]
#   %arg235_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg235_1]
#   %view_46 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_124, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_46, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_50 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_46, %getitem_61), kwargs = {})
#   %add_125 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_60, 1e-05), kwargs = {})
#   %rsqrt_42 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_125,), kwargs = {})
#   %mul_100 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_50, %rsqrt_42), kwargs = {})
#   %view_47 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_100, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_300 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg224_1, 0), kwargs = {})
#   %unsqueeze_301 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_300, 2), kwargs = {})
#   %unsqueeze_302 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_301, 3), kwargs = {})
#   %mul_101 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_47, %unsqueeze_302), kwargs = {})
#   %unsqueeze_303 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg225_1, 0), kwargs = {})
#   %unsqueeze_304 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_303, 2), kwargs = {})
#   %unsqueeze_305 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_304, 3), kwargs = {})
#   %add_126 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_101, %unsqueeze_305), kwargs = {})
#   %convolution_59 : Tensor "f32[1, 257, 4, 16][16448, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_126, %arg226_1, %arg227_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %split_with_sizes_8 : [num_users=3] = call_function[target=torch.ops.aten.split_with_sizes.default](args = (%convolution_59, [1, 128, 128], 1), kwargs = {})
#   %relu_8 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.relu.default](args = (%getitem_64,), kwargs = {})
#   %expand_8 : Tensor "f32[1, 128, 4, 16][512, 4, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%sum_18, [1, 128, 4, 16]), kwargs = {})
#   %mul_103 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%relu_8, %expand_8), kwargs = {})
#   %convolution_60 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%mul_103, %arg228_1, %arg229_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_127 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_124, %convolution_60), kwargs = {})
#   %view_48 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_127, [1, 1, 128, 64]), kwargs = {})
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_48, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_52 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_48, %getitem_66), kwargs = {})
#   %add_128 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_65, 1e-05), kwargs = {})
#   %rsqrt_43 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_128,), kwargs = {})
#   %mul_104 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_52, %rsqrt_43), kwargs = {})
#   %view_49 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_104, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_306 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg230_1, 0), kwargs = {})
#   %unsqueeze_307 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_306, 2), kwargs = {})
#   %unsqueeze_308 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_307, 3), kwargs = {})
#   %mul_105 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_49, %unsqueeze_308), kwargs = {})
#   %unsqueeze_309 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg231_1, 0), kwargs = {})
#   %unsqueeze_310 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_309, 2), kwargs = {})
#   %unsqueeze_311 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_310, 3), kwargs = {})
#   %add_129 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_105, %unsqueeze_311), kwargs = {})
#   %convolution_61 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_129, %arg232_1, %arg233_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %neg_24 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%convolution_61,), kwargs = {})
#   %exp_33 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_24,), kwargs = {})
#   %add_130 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp_33, 1), kwargs = {})
#   %div_33 : Tensor "f32[1, 256, 4, 16][16384, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convolution_61, %add_130), kwargs = {})
#   %convolution_62 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%div_33, %arg234_1, %arg235_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add_131 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_127, %convolution_62), kwargs = {})
#   %view_50 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_131, [1, 1, 128, 64]), kwargs = {})
#   return %view_50
triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_63 = async_compile.triton('triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_63', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 128}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_63', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 65536, 'x': 99328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_63(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 64
    xnumel = 128
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 128*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (x1 + 128*y0), xmask & ymask)
    tmp2 = tl.load(in_ptr2 + (x1), xmask, eviction_policy='evict_last')
    tmp5 = tl.load(in_ptr3 + (x1 + 128*y0), xmask & ymask)
    tmp6 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(out_ptr0 + (y0 + 64*x1), tmp8, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ts/ctsteyeexht5qcma5lf6jmpxcxkt2wtqrtponiqsbh5lssueqwvv.py
# Topologically Sorted Source Nodes: [x_134], Original ATen: [aten.native_group_norm]
# Source node to ATen node mapping:
#   x_134 => var_mean_20
# Graph fragment:
#   %view_50 : Tensor "f32[1, 1, 128, 64][8192, 64, 64, 1]cuda:0" = PlaceHolder[target=view_50]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_50, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_68,%buf275
triton_red_fused_native_group_norm_64 = async_compile.triton('triton_red_fused_native_group_norm_64', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 1, 'r0_': 8192},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_native_group_norm_64', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'r0_': 32768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_native_group_norm_64(in_ptr0, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 8192
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    tmp2_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp2_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_0 = r0_index
        tmp0 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
        tmp2_mean_next, tmp2_m2_next, tmp2_weight_next = triton_helpers.welford_reduce(
            tmp1, tmp2_mean, tmp2_m2, tmp2_weight, roffset == 0
        )
        tmp2_mean = tl.where(r0_mask, tmp2_mean_next, tmp2_mean)
        tmp2_m2 = tl.where(r0_mask, tmp2_m2_next, tmp2_m2)
        tmp2_weight = tl.where(r0_mask, tmp2_weight_next, tmp2_weight)
    tmp3, tmp4, tmp5 = triton_helpers.welford(tmp2_mean, tmp2_m2, tmp2_weight, 1)
    tmp2 = tmp3[:, None]
    tmp6 = tmp4[:, None]
    tmp7 = tmp5[:, None]
    tl.store(out_ptr0 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp2, None)
    tl.store(out_ptr1 + (tl.full([1, 1], 0, tl.int32).broadcast_to(XBLOCK, 1)), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/w5/cw5eqpejlgfif2myogbhftaj3up76xm3hnz2roe4z2e37llugspf.py
# Topologically Sorted Source Nodes: [x_134, reshape_10, x_135, x_136], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   reshape_10 => view_52
#   x_134 => add_132, add_133, mul_106, mul_107, rsqrt_44, sub_53, unsqueeze_312, unsqueeze_313, unsqueeze_314, unsqueeze_315, unsqueeze_316, unsqueeze_317, var_mean_20, view_51
#   x_135 => permute_5
#   x_136 => clone_5
# Graph fragment:
#   %view_50 : Tensor "f32[1, 1, 128, 64][8192, 64, 64, 1]cuda:0" = PlaceHolder[target=view_50]
#   %getitem_68 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_68]
#   %buf275 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf275]
#   %arg236_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg236_1]
#   %arg237_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg237_1]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_50, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_53 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_50, %getitem_68), kwargs = {})
#   %add_132 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_67, 1e-05), kwargs = {})
#   %rsqrt_44 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_132,), kwargs = {})
#   %mul_106 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_53, %rsqrt_44), kwargs = {})
#   %view_51 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_106, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_312 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg236_1, 0), kwargs = {})
#   %unsqueeze_313 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_312, 2), kwargs = {})
#   %unsqueeze_314 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_313, 3), kwargs = {})
#   %mul_107 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_51, %unsqueeze_314), kwargs = {})
#   %unsqueeze_315 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg237_1, 0), kwargs = {})
#   %unsqueeze_316 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_315, 2), kwargs = {})
#   %unsqueeze_317 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_316, 3), kwargs = {})
#   %add_133 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_107, %unsqueeze_317), kwargs = {})
#   %view_52 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_133, [1, 128, 2, 2, 4, 4]), kwargs = {})
#   %permute_5 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 4, 32, 1, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_52, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_5,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_5
triton_poi_fused_clone_native_group_norm_permute_view_65 = async_compile.triton('triton_poi_fused_clone_native_group_norm_permute_view_65', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_group_norm_permute_view_65', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 66560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_group_norm_permute_view_65(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 8192
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 2)
    x1 = ((xindex // 2) % 4)
    x2 = ((xindex // 8) % 2)
    x3 = ((xindex // 16) % 4)
    x4 = xindex // 64
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x1 + 4*x3 + 16*x0 + 32*x2 + 64*x4), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (0))
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK])
    tmp4 = tl.load(in_ptr2 + (0))
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK])
    tmp12 = tl.load(in_ptr3 + (x4), None, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr4 + (x4), None, eviction_policy='evict_last')
    tmp3 = tmp0 - tmp2
    tmp6 = tl.full([1], 8192.0, tl.float32)
    tmp7 = (tmp5 / tmp6)
    tmp8 = tl.full([1], 1e-05, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = libdevice.rsqrt(tmp9)
    tmp11 = tmp3 * tmp10
    tmp13 = tmp11 * tmp12
    tmp15 = tmp13 + tmp14
    tl.store(out_ptr0 + (x5), tmp15, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2p/c2p3p2yeek5ufxlo4hrxukydhkjzpspuy5tclgif7csmsvw2wh5v.py
# Topologically Sorted Source Nodes: [x_134, reshape_10, x_135, x_136, x_137], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
# Source node to ATen node mapping:
#   reshape_10 => view_52
#   x_134 => add_132, add_133, mul_106, mul_107, rsqrt_44, sub_53, unsqueeze_312, unsqueeze_313, unsqueeze_314, unsqueeze_315, unsqueeze_316, unsqueeze_317, var_mean_20, view_51
#   x_135 => permute_5
#   x_136 => clone_5, view_53
#   x_137 => convolution_63
# Graph fragment:
#   %clone_5 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0" = PlaceHolder[target=clone_5]
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_50, [2, 3]), kwargs = {correction: 0, keepdim: True})
#   %sub_53 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_50, %getitem_68), kwargs = {})
#   %add_132 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_67, 1e-05), kwargs = {})
#   %rsqrt_44 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_132,), kwargs = {})
#   %mul_106 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_53, %rsqrt_44), kwargs = {})
#   %view_51 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_106, [1, 128, 4, 16]), kwargs = {})
#   %unsqueeze_312 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg236_1, 0), kwargs = {})
#   %unsqueeze_313 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_312, 2), kwargs = {})
#   %unsqueeze_314 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_313, 3), kwargs = {})
#   %mul_107 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_51, %unsqueeze_314), kwargs = {})
#   %unsqueeze_315 : Tensor "f32[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg237_1, 0), kwargs = {})
#   %unsqueeze_316 : Tensor "f32[1, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_315, 2), kwargs = {})
#   %unsqueeze_317 : Tensor "f32[1, 128, 1, 1][128, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_316, 3), kwargs = {})
#   %add_133 : Tensor "f32[1, 128, 4, 16][8192, 64, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_107, %unsqueeze_317), kwargs = {})
#   %view_52 : Tensor "f32[1, 128, 2, 2, 4, 4][8192, 64, 32, 16, 4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_133, [1, 128, 2, 2, 4, 4]), kwargs = {})
#   %permute_5 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 4, 32, 1, 16]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_52, [0, 1, 4, 2, 5, 3]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 128, 4, 2, 4, 2][8192, 64, 16, 8, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_5,), kwargs = {memory_format: torch.contiguous_format})
#   %view_53 : Tensor "f32[1, 128, 8, 8][8192, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_5, [1, 128, 8, 8]), kwargs = {})
#   %convolution_63 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_53, %arg238_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf278
triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_66 = async_compile.triton('triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_66', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_66', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 65536, 'x': 32768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_66(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 128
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
    tl.store(out_ptr0 + (y0 + 128*x1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uc/cuc7da5r7enlkw3gbrckmt77b6dhqa7ee4pyb4acnlcsxudmyzhs.py
# Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten._native_batch_norm_legit_no_training, aten.mean]
# Source node to ATen node mapping:
#   x_138 => add_134, add_135, mul_108, mul_109, rsqrt_45, sub_54, unsqueeze_318, unsqueeze_319, unsqueeze_320, unsqueeze_321, unsqueeze_322, unsqueeze_323, unsqueeze_324, unsqueeze_325
#   x_139 => mean
# Graph fragment:
#   %convolution_63 : Tensor "f32[1, 256, 8, 8][16384, 1, 2048, 256]cuda:0" = PlaceHolder[target=convolution_63]
#   %arg239_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg239_1]
#   %arg240_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg240_1]
#   %arg241_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg241_1]
#   %arg242_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg242_1]
#   %buf280 : Tensor "f32[1, 256, 1, 1][256, 1, 256, 256]cuda:0" = PlaceHolder[target=buf280]
#   %unsqueeze_318 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg239_1, -1), kwargs = {})
#   %unsqueeze_319 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_318, -1), kwargs = {})
#   %sub_54 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%convolution_63, %unsqueeze_319), kwargs = {})
#   %add_134 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg240_1, 1e-05), kwargs = {})
#   %rsqrt_45 : Tensor "f32[256][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_134,), kwargs = {})
#   %unsqueeze_320 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%rsqrt_45, -1), kwargs = {})
#   %unsqueeze_321 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_320, -1), kwargs = {})
#   %mul_108 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_54, %unsqueeze_321), kwargs = {})
#   %unsqueeze_322 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg241_1, -1), kwargs = {})
#   %unsqueeze_323 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_322, -1), kwargs = {})
#   %mul_109 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_108, %unsqueeze_323), kwargs = {})
#   %unsqueeze_324 : Tensor "f32[256, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg242_1, -1), kwargs = {})
#   %unsqueeze_325 : Tensor "f32[256, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_324, -1), kwargs = {})
#   %add_135 : Tensor "f32[1, 256, 8, 8][16384, 64, 8, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_109, %unsqueeze_325), kwargs = {})
#   %mean : Tensor "f32[1, 256, 1, 1][256, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_135, [-1, -2], True), kwargs = {})
#   return %buf280,%mean
triton_per_fused__native_batch_norm_legit_no_training_mean_67 = async_compile.triton('triton_per_fused__native_batch_norm_legit_no_training_mean_67', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__native_batch_norm_legit_no_training_mean_67', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 71680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__native_batch_norm_legit_no_training_mean_67(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    tmp0 = tl.load(in_ptr0 + (x0 + 256*r0_1), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tl.full([1, 1], 64.0, tl.float32)
    tmp17 = (tmp15 / tmp16)
    tl.store(in_out_ptr0 + (x0), tmp17, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1 = args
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
            del buf4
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
            assert_size_stride(arg16_1, (32, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_8, x_9], Original ATen: [aten.silu, aten.convolution]
            buf11 = extern_kernels.convolution(buf10, arg16_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf11, (1, 32, 128, 128), (524288, 1, 4096, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del arg16_1
            del buf10
            assert_size_stride_grouped((arg17_1, arg18_1, arg19_1, arg20_1), ((32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf12 = buf11; del buf11  # reuse
            # Topologically Sorted Source Nodes: [x_10], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_4.run(buf12, arg17_1, arg18_1, arg19_1, arg20_1, 524288, stream=raw_stream0)
            del arg17_1
            del arg18_1
            del arg19_1
            del arg20_1
            assert_size_stride(arg21_1, (64, 32, 1, 1), (32, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_10, x_11], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf13 = extern_kernels.convolution(buf12, arg21_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf13, (1, 64, 128, 128), (1048576, 1, 8192, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            del buf12
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1, arg25_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf14 = buf13; del buf13  # reuse
            buf15 = buf14; del buf14  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_13], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_5.run(buf15, arg22_1, arg23_1, arg24_1, arg25_1, 1048576, stream=raw_stream0)
            del arg22_1
            del arg23_1
            del arg24_1
            del arg25_1
            assert_size_stride(arg26_1, (64, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_13, x_14], Original ATen: [aten.silu, aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg26_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=64, bias=None)
            assert_tensor_metadata(buf16, (1, 64, 64, 64), (262144, 1, 4096, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg26_1
            del buf15
            assert_size_stride_grouped((arg27_1, arg28_1, arg29_1, arg30_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf17 = buf16; del buf16  # reuse
            buf18 = buf17; del buf17  # reuse
            # Topologically Sorted Source Nodes: [x_15, x_16], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_6.run(buf18, arg27_1, arg28_1, arg29_1, arg30_1, 262144, stream=raw_stream0)
            del arg27_1
            del arg28_1
            del arg29_1
            del arg30_1
            assert_size_stride(arg31_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_16, x_17], Original ATen: [aten.silu, aten.convolution]
            buf19 = extern_kernels.convolution(buf18, arg31_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf19, (1, 64, 64, 64), (262144, 1, 4096, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg31_1
            del buf18
            assert_size_stride_grouped((arg32_1, arg33_1, arg34_1, arg35_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf20 = buf19; del buf19  # reuse
            # Topologically Sorted Source Nodes: [x_18], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_7.run(buf20, arg32_1, arg33_1, arg34_1, arg35_1, 262144, stream=raw_stream0)
            del arg32_1
            del arg33_1
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_19], Original ATen: [aten.convolution]
            buf21 = extern_kernels.convolution(buf20, arg36_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf21, (1, 128, 64, 64), (524288, 1, 8192, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            assert_size_stride_grouped((arg37_1, arg38_1, arg39_1, arg40_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf22 = buf21; del buf21  # reuse
            buf23 = buf22; del buf22  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_21], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_8.run(buf23, arg37_1, arg38_1, arg39_1, arg40_1, 524288, stream=raw_stream0)
            del arg37_1
            del arg38_1
            del arg39_1
            del arg40_1
            assert_size_stride(arg41_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_21, x_22], Original ATen: [aten.silu, aten.convolution]
            buf24 = extern_kernels.convolution(buf23, arg41_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf24, (1, 128, 64, 64), (524288, 1, 8192, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            del buf23
            assert_size_stride_grouped((arg42_1, arg43_1, arg44_1, arg45_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf25 = buf24; del buf24  # reuse
            buf26 = buf25; del buf25  # reuse
            # Topologically Sorted Source Nodes: [x_23, x_24], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_8.run(buf26, arg42_1, arg43_1, arg44_1, arg45_1, 524288, stream=raw_stream0)
            del arg42_1
            del arg43_1
            del arg44_1
            del arg45_1
            assert_size_stride(arg46_1, (64, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_24, x_25], Original ATen: [aten.silu, aten.convolution]
            buf27 = extern_kernels.convolution(buf26, arg46_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf27, (1, 64, 64, 64), (262144, 1, 4096, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            del buf26
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1, arg50_1), ((64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf28 = buf27; del buf27  # reuse
            # Topologically Sorted Source Nodes: [x_26, x_27], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_add_9.run(buf28, arg47_1, arg48_1, arg49_1, arg50_1, buf20, 262144, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            del arg50_1
            del buf20
            assert_size_stride(arg51_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_26, x_27, x_28], Original ATen: [aten._native_batch_norm_legit_no_training, aten.add, aten.convolution]
            buf29 = extern_kernels.convolution(buf28, arg51_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 128, 64, 64), (524288, 1, 8192, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg51_1
            del buf28
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1, arg55_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf30 = buf29; del buf29  # reuse
            buf31 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [x_29, x_30], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_8.run(buf31, arg52_1, arg53_1, arg54_1, arg55_1, 524288, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del arg54_1
            del arg55_1
            assert_size_stride(arg56_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_30, x_31], Original ATen: [aten.silu, aten.convolution]
            buf32 = extern_kernels.convolution(buf31, arg56_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf32, (1, 128, 32, 32), (131072, 1, 4096, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg56_1
            del buf31
            assert_size_stride_grouped((arg57_1, arg58_1, arg59_1, arg60_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf33 = buf32; del buf32  # reuse
            buf34 = buf33; del buf33  # reuse
            # Topologically Sorted Source Nodes: [x_32, x_33], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_10.run(buf34, arg57_1, arg58_1, arg59_1, arg60_1, 131072, stream=raw_stream0)
            del arg57_1
            del arg58_1
            del arg59_1
            del arg60_1
            assert_size_stride(arg61_1, (128, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_33, x_34], Original ATen: [aten.silu, aten.convolution]
            buf35 = extern_kernels.convolution(buf34, arg61_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf35, (1, 128, 32, 32), (131072, 1, 4096, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg61_1
            del buf34
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1, arg65_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf36 = buf35; del buf35  # reuse
            # Topologically Sorted Source Nodes: [x_35], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_11.run(buf36, arg62_1, arg63_1, arg64_1, arg65_1, 131072, stream=raw_stream0)
            del arg62_1
            del arg63_1
            del arg64_1
            del arg65_1
            assert_size_stride(arg66_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_35, x_36], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf37 = extern_kernels.convolution(buf36, arg66_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf37, (1, 128, 32, 32), (131072, 1, 4096, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg66_1
            del buf36
            assert_size_stride_grouped((arg67_1, arg68_1, arg69_1, arg70_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf38 = buf37; del buf37  # reuse
            buf39 = buf38; del buf38  # reuse
            # Topologically Sorted Source Nodes: [x_37, x_38], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_10.run(buf39, arg67_1, arg68_1, arg69_1, arg70_1, 131072, stream=raw_stream0)
            del arg67_1
            del arg68_1
            del arg69_1
            del arg70_1
            assert_size_stride(arg71_1, (64, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_38, x_39], Original ATen: [aten.silu, aten.convolution]
            buf40 = extern_kernels.convolution(buf39, arg71_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf40, (1, 64, 32, 32), (65536, 1, 2048, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg71_1
            del buf39
            buf41 = empty_strided_cuda((1, 1, 1, 1, 8, 64), (512, 512, 512, 512, 1, 8), torch.float32)
            buf42 = empty_strided_cuda((1, 1, 1, 1, 8, 64), (512, 512, 512, 512, 1, 8), torch.float32)
            buf43 = empty_strided_cuda((1, 1, 1, 1, 8, 64), (512, 512, 512, 512, 1, 8), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_12.run(buf40, buf41, buf42, buf43, 512, 128, stream=raw_stream0)
            buf44 = empty_strided_cuda((1, 1, 1, 1, 8), (8, 8, 8, 8, 1), torch.float32)
            buf45 = empty_strided_cuda((1, 1, 1, 1, 8), (8, 8, 8, 8, 1), torch.float32)
            buf46 = empty_strided_cuda((1, 1, 1, 1, 8), (8, 8, 8, 8, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13.run(buf41, buf42, buf43, buf44, buf45, buf46, 8, 64, stream=raw_stream0)
            buf47 = empty_strided_cuda((1, 1, 1, 1), (1, 1, 1, 1), torch.float32)
            buf48 = empty_strided_cuda((1, 1, 1, 1), (1, 1, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14.run(buf44, buf45, buf46, buf47, buf48, 1, 8, stream=raw_stream0)
            assert_size_stride_grouped((arg72_1, arg73_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf50 = empty_strided_cuda((1, 64, 4, 256), (65536, 1, 16384, 64), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_native_group_norm_permute_view_15.run(buf40, buf47, buf48, arg72_1, arg73_1, buf50, 65536, stream=raw_stream0)
            del arg72_1
            del arg73_1
            assert_size_stride(arg74_1, (129, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution]
            buf51 = extern_kernels.convolution(buf50, arg74_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf51, (1, 129, 4, 256), (132096, 1, 33024, 129), torch.float32, 'torch.ops.aten.convolution.default')
            del arg74_1
            assert_size_stride(arg75_1, (129, ), (1, ), 'input')
            buf52 = reinterpret_tensor(buf46, (1, 1, 4, 1, 2), (8, 8, 2, 8, 1), 0); del buf46  # reuse
            buf53 = reinterpret_tensor(buf45, (1, 1, 4, 1, 2), (8, 8, 2, 8, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16.run(buf51, arg75_1, buf52, buf53, 8, 128, stream=raw_stream0)
            buf54 = empty_strided_cuda((1, 1, 4, 1), (4, 4, 1, 4), torch.float32)
            buf55 = empty_strided_cuda((1, 1, 4, 1), (4, 4, 1, 4), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17.run(buf52, buf53, buf54, buf55, 4, 2, stream=raw_stream0)
            buf56 = reinterpret_tensor(buf43, (1, 64, 4, 1, 2), (512, 1, 128, 512, 64), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, context_scores, mul, context_vector], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18.run(buf51, arg75_1, buf54, buf55, buf56, 512, 128, stream=raw_stream0)
            buf57 = empty_strided_cuda((1, 64, 4, 1), (256, 4, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, context_scores, mul, context_vector], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19.run(buf56, buf57, 64, 4, 2, stream=raw_stream0)
            buf58 = buf50; del buf50  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20.run(buf51, arg75_1, buf57, buf58, 65536, stream=raw_stream0)
            del arg75_1
            del buf51
            assert_size_stride(arg76_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf59 = extern_kernels.convolution(buf58, arg76_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf59, (1, 64, 4, 256), (65536, 1, 16384, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg76_1
            assert_size_stride(arg77_1, (64, ), (1, ), 'input')
            buf60 = reinterpret_tensor(buf56, (1, 1, 1, 1, 8, 64), (512, 512, 512, 512, 1, 8), 0); del buf56  # reuse
            buf61 = buf42; del buf42  # reuse
            buf62 = buf41; del buf41  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_21.run(buf40, buf59, arg77_1, buf60, buf61, buf62, 512, 128, stream=raw_stream0)
            buf63 = reinterpret_tensor(buf53, (1, 1, 1, 1, 8), (8, 8, 8, 8, 1), 0); del buf53  # reuse
            buf64 = reinterpret_tensor(buf52, (1, 1, 1, 1, 8), (8, 8, 8, 8, 1), 0); del buf52  # reuse
            buf65 = buf44; del buf44  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13.run(buf60, buf61, buf62, buf63, buf64, buf65, 8, 64, stream=raw_stream0)
            buf66 = buf48; del buf48  # reuse
            buf67 = buf47; del buf47  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14.run(buf63, buf64, buf65, buf66, buf67, 1, 8, stream=raw_stream0)
            assert_size_stride_grouped((arg78_1, arg79_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf69 = buf58; del buf58  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_22.run(buf40, buf59, arg77_1, buf66, buf67, arg78_1, arg79_1, buf69, 65536, stream=raw_stream0)
            del arg78_1
            del arg79_1
            assert_size_stride(arg80_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf70 = extern_kernels.convolution(buf69, arg80_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf70, (1, 128, 4, 256), (131072, 1, 32768, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg80_1
            del buf69
            assert_size_stride(arg81_1, (128, ), (1, ), 'input')
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43, x_44], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23.run(buf71, arg81_1, 131072, stream=raw_stream0)
            del arg81_1
            assert_size_stride(arg82_1, (64, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43, x_44, x_46], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf72 = extern_kernels.convolution(buf71, arg82_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf72, (1, 64, 4, 256), (65536, 1, 16384, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg82_1
            del buf71
            assert_size_stride(arg83_1, (64, ), (1, ), 'input')
            buf73 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [reshape, x_40, x_41, group_norm, qkv, split, relu, expand_as, out, out_1, x_42, group_norm_1, x_43, x_44, x_46, x_47], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_24.run(buf73, buf40, arg77_1, buf72, arg83_1, 65536, stream=raw_stream0)
            del arg77_1
            del arg83_1
            del buf40
            buf74 = buf62; del buf62  # reuse
            buf75 = buf61; del buf61  # reuse
            buf76 = buf60; del buf60  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_group_norm_25.run(buf73, buf74, buf75, buf76, 512, 128, stream=raw_stream0)
            buf77 = buf65; del buf65  # reuse
            buf78 = buf64; del buf64  # reuse
            buf79 = buf63; del buf63  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13.run(buf74, buf75, buf76, buf77, buf78, buf79, 8, 64, stream=raw_stream0)
            buf80 = buf67; del buf67  # reuse
            buf81 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14.run(buf77, buf78, buf79, buf80, buf81, 1, 8, stream=raw_stream0)
            assert_size_stride_grouped((arg84_1, arg85_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf83 = buf72; del buf72  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_native_group_norm_26.run(buf73, buf80, buf81, arg84_1, arg85_1, buf83, 65536, stream=raw_stream0)
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (129, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1], Original ATen: [aten.native_group_norm, aten.convolution]
            buf84 = extern_kernels.convolution(buf83, arg86_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf84, (1, 129, 4, 256), (132096, 1, 33024, 129), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            assert_size_stride(arg87_1, (129, ), (1, ), 'input')
            buf85 = reinterpret_tensor(buf79, (1, 1, 4, 1, 2), (8, 8, 2, 8, 1), 0); del buf79  # reuse
            buf86 = reinterpret_tensor(buf78, (1, 1, 4, 1, 2), (8, 8, 2, 8, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_16.run(buf84, arg87_1, buf85, buf86, 8, 128, stream=raw_stream0)
            buf87 = buf55; del buf55  # reuse
            buf88 = buf54; del buf54  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_17.run(buf85, buf86, buf87, buf88, 4, 2, stream=raw_stream0)
            buf89 = reinterpret_tensor(buf76, (1, 64, 4, 1, 2), (512, 1, 128, 512, 64), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, context_scores_2, mul_2, context_vector_1], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_18.run(buf84, arg87_1, buf87, buf88, buf89, 512, 128, stream=raw_stream0)
            buf90 = buf57; del buf57  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, context_scores_2, mul_2, context_vector_1], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_19.run(buf89, buf90, 64, 4, 2, stream=raw_stream0)
            buf91 = buf83; del buf83  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_20.run(buf84, arg87_1, buf90, buf91, 65536, stream=raw_stream0)
            del arg87_1
            del buf84
            assert_size_stride(arg88_1, (64, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf92 = extern_kernels.convolution(buf91, arg88_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf92, (1, 64, 4, 256), (65536, 1, 16384, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg88_1
            assert_size_stride(arg89_1, (64, ), (1, ), 'input')
            buf93 = reinterpret_tensor(buf89, (1, 1, 1, 1, 8, 64), (512, 512, 512, 512, 1, 8), 0); del buf89  # reuse
            buf94 = buf75; del buf75  # reuse
            buf95 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_27.run(buf73, buf92, arg89_1, buf93, buf94, buf95, 512, 128, stream=raw_stream0)
            buf96 = reinterpret_tensor(buf86, (1, 1, 1, 1, 8), (8, 8, 8, 8, 1), 0); del buf86  # reuse
            buf97 = reinterpret_tensor(buf85, (1, 1, 1, 1, 8), (8, 8, 8, 8, 1), 0); del buf85  # reuse
            buf98 = buf77; del buf77  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_13.run(buf93, buf94, buf95, buf96, buf97, buf98, 8, 64, stream=raw_stream0)
            del buf93
            del buf94
            buf99 = buf81; del buf81  # reuse
            buf100 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14.run(buf96, buf97, buf98, buf99, buf100, 1, 8, stream=raw_stream0)
            assert_size_stride_grouped((arg90_1, arg91_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf102 = buf91; del buf91  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_28.run(buf73, buf92, arg89_1, buf99, buf100, arg90_1, arg91_1, buf102, 65536, stream=raw_stream0)
            del arg90_1
            del arg91_1
            assert_size_stride(arg92_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3, x_49], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf103 = extern_kernels.convolution(buf102, arg92_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf103, (1, 128, 4, 256), (131072, 1, 32768, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg92_1
            assert_size_stride(arg93_1, (128, ), (1, ), 'input')
            buf104 = buf103; del buf103  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3, x_49, x_50], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_23.run(buf104, arg93_1, 131072, stream=raw_stream0)
            del arg93_1
            assert_size_stride(arg94_1, (64, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3, x_49, x_50, x_52], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf105 = extern_kernels.convolution(buf104, arg94_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf105, (1, 64, 4, 256), (65536, 1, 16384, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del arg94_1
            del buf104
            assert_size_stride(arg95_1, (64, ), (1, ), 'input')
            buf106 = reinterpret_tensor(buf102, (1, 1, 64, 1024), (65536, 1024, 1024, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [group_norm_2, qkv_1, split_1, relu_1, expand_as_1, out_3, out_4, x_48, group_norm_3, x_49, x_50, x_52, x_53, x_54], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_29.run(buf73, buf92, arg89_1, buf105, arg95_1, buf106, 1024, 64, stream=raw_stream0)
            del arg89_1
            del arg95_1
            del buf105
            del buf73
            buf107 = buf98; del buf98  # reuse
            buf108 = buf97; del buf97  # reuse
            buf109 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [x_54], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_native_group_norm_30.run(buf106, buf107, buf108, buf109, 8, 8192, stream=raw_stream0)
            buf110 = buf99; del buf99  # reuse
            buf111 = buf100; del buf100  # reuse
            # Topologically Sorted Source Nodes: [x_54], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_group_norm_permute_view_14.run(buf107, buf108, buf109, buf110, buf111, 1, 8, stream=raw_stream0)
            del buf107
            del buf108
            del buf109
            assert_size_stride_grouped((arg96_1, arg97_1), ((64, ), (64, )), ((1, ), (1, )), 'input')
            buf113 = reinterpret_tensor(buf92, (1, 64, 16, 2, 16, 2), (65536, 1024, 64, 32, 2, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [x_54, reshape_2, x_55, x_56], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_group_norm_permute_view_31.run(buf106, buf110, buf111, arg96_1, arg97_1, buf113, 65536, stream=raw_stream0)
            del arg96_1
            del arg97_1
            buf114 = reinterpret_tensor(buf106, (1, 64, 32, 32), (65536, 1, 2048, 64), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_54, reshape_2, x_55, x_56, x_57], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_32.run(buf113, buf114, 64, 1024, stream=raw_stream0)
            del buf113
            assert_size_stride(arg98_1, (128, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_54, reshape_2, x_55, x_56, x_57], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            buf115 = extern_kernels.convolution(buf114, arg98_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf115, (1, 128, 32, 32), (131072, 1, 4096, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg98_1
            del buf114
            assert_size_stride_grouped((arg99_1, arg100_1, arg101_1, arg102_1), ((128, ), (128, ), (128, ), (128, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf116 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [x_58], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_11.run(buf116, arg99_1, arg100_1, arg101_1, arg102_1, 131072, stream=raw_stream0)
            del arg100_1
            del arg101_1
            del arg102_1
            del arg99_1
            assert_size_stride(arg103_1, (256, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_58, x_59], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf117 = extern_kernels.convolution(buf116, arg103_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf117, (1, 256, 32, 32), (262144, 1, 8192, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg103_1
            del buf116
            assert_size_stride_grouped((arg104_1, arg105_1, arg106_1, arg107_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf118 = buf117; del buf117  # reuse
            buf119 = buf118; del buf118  # reuse
            # Topologically Sorted Source Nodes: [x_60, x_61], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_33.run(buf119, arg104_1, arg105_1, arg106_1, arg107_1, 262144, stream=raw_stream0)
            del arg104_1
            del arg105_1
            del arg106_1
            del arg107_1
            assert_size_stride(arg108_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_61, x_62], Original ATen: [aten.silu, aten.convolution]
            buf120 = extern_kernels.convolution(buf119, arg108_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf120, (1, 256, 16, 16), (65536, 1, 4096, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg108_1
            del buf119
            assert_size_stride_grouped((arg109_1, arg110_1, arg111_1, arg112_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf121 = buf120; del buf120  # reuse
            buf122 = buf121; del buf121  # reuse
            # Topologically Sorted Source Nodes: [x_63, x_64], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_34.run(buf122, arg109_1, arg110_1, arg111_1, arg112_1, 65536, stream=raw_stream0)
            del arg109_1
            del arg110_1
            del arg111_1
            del arg112_1
            assert_size_stride(arg113_1, (192, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_64, x_65], Original ATen: [aten.silu, aten.convolution]
            buf123 = extern_kernels.convolution(buf122, arg113_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf123, (1, 192, 16, 16), (49152, 1, 3072, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            del buf122
            assert_size_stride_grouped((arg114_1, arg115_1, arg116_1, arg117_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf124 = buf123; del buf123  # reuse
            # Topologically Sorted Source Nodes: [x_66], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf124, arg114_1, arg115_1, arg116_1, arg117_1, 49152, stream=raw_stream0)
            del arg114_1
            del arg115_1
            del arg116_1
            del arg117_1
            assert_size_stride(arg118_1, (192, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_66, x_67], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf125 = extern_kernels.convolution(buf124, arg118_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf125, (1, 192, 16, 16), (49152, 1, 3072, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg118_1
            del buf124
            assert_size_stride_grouped((arg119_1, arg120_1, arg121_1, arg122_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf126 = buf125; del buf125  # reuse
            buf127 = buf126; del buf126  # reuse
            # Topologically Sorted Source Nodes: [x_68, x_69], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_36.run(buf127, arg119_1, arg120_1, arg121_1, arg122_1, 49152, stream=raw_stream0)
            del arg119_1
            del arg120_1
            del arg121_1
            del arg122_1
            assert_size_stride(arg123_1, (96, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_69, x_70], Original ATen: [aten.silu, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg123_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf128, (1, 96, 16, 16), (24576, 1, 1536, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg123_1
            del buf127
            assert_size_stride_grouped((arg124_1, arg125_1), ((96, ), (96, )), ((1, ), (1, )), 'input')
            buf132 = empty_strided_cuda((1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_37.run(buf128, arg124_1, arg125_1, buf132, 1, 24576, stream=raw_stream0)
            del arg124_1
            del arg125_1
            assert_size_stride(arg126_1, (193, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution]
            buf133 = extern_kernels.convolution(buf132, arg126_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf133, (1, 193, 4, 64), (49408, 1, 12352, 193), torch.float32, 'torch.ops.aten.convolution.default')
            del arg126_1
            assert_size_stride(arg127_1, (193, ), (1, ), 'input')
            buf134 = buf88; del buf88  # reuse
            buf135 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38.run(buf133, arg127_1, buf134, buf135, 4, 64, stream=raw_stream0)
            buf136 = empty_strided_cuda((1, 96, 4, 1), (384, 1, 96, 384), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, context_scores_4, mul_4, context_vector_2], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39.run(buf133, arg127_1, buf134, buf135, buf136, 384, 64, stream=raw_stream0)
            buf137 = buf132; del buf132  # reuse
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40.run(buf133, arg127_1, buf136, buf137, 24576, stream=raw_stream0)
            del arg127_1
            del buf133
            assert_size_stride(arg128_1, (96, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf138 = extern_kernels.convolution(buf137, arg128_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf138, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg128_1
            assert_size_stride_grouped((arg129_1, arg130_1, arg131_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf142 = buf137; del buf137  # reuse
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_41.run(buf128, buf138, arg129_1, arg130_1, arg131_1, buf142, 1, 24576, stream=raw_stream0)
            del arg130_1
            del arg131_1
            assert_size_stride(arg132_1, (192, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf143 = extern_kernels.convolution(buf142, arg132_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf143, (1, 192, 4, 64), (49152, 1, 12288, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg132_1
            assert_size_stride(arg133_1, (192, ), (1, ), 'input')
            buf144 = buf143; del buf143  # reuse
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74, x_75], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42.run(buf144, arg133_1, 49152, stream=raw_stream0)
            del arg133_1
            assert_size_stride(arg134_1, (96, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74, x_75, x_77], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf145 = extern_kernels.convolution(buf144, arg134_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf145, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg134_1
            del buf144
            assert_size_stride_grouped((arg135_1, arg136_1, arg137_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf146 = buf138; del buf138  # reuse
            buf150 = buf142; del buf142  # reuse
            # Topologically Sorted Source Nodes: [reshape_4, x_71, x_72, group_norm_5, qkv_2, split_2, relu_2, expand_as_2, out_6, out_7, x_73, group_norm_6, x_74, x_75, x_77, x_78, group_norm_7], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_43.run(buf146, buf128, arg129_1, buf145, arg135_1, arg136_1, arg137_1, buf150, 1, 24576, stream=raw_stream0)
            del arg129_1
            del arg135_1
            del arg136_1
            del arg137_1
            del buf128
            del buf145
            assert_size_stride(arg138_1, (193, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3], Original ATen: [aten.native_group_norm, aten.convolution]
            buf151 = extern_kernels.convolution(buf150, arg138_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf151, (1, 193, 4, 64), (49408, 1, 12352, 193), torch.float32, 'torch.ops.aten.convolution.default')
            del arg138_1
            assert_size_stride(arg139_1, (193, ), (1, ), 'input')
            buf152 = buf135; del buf135  # reuse
            buf153 = buf134; del buf134  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38.run(buf151, arg139_1, buf152, buf153, 4, 64, stream=raw_stream0)
            buf154 = buf136; del buf136  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, context_scores_6, mul_6, context_vector_3], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39.run(buf151, arg139_1, buf152, buf153, buf154, 384, 64, stream=raw_stream0)
            buf155 = buf150; del buf150  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40.run(buf151, arg139_1, buf154, buf155, 24576, stream=raw_stream0)
            del arg139_1
            del buf151
            assert_size_stride(arg140_1, (96, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf156 = extern_kernels.convolution(buf155, arg140_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf156, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg140_1
            assert_size_stride_grouped((arg141_1, arg142_1, arg143_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf160 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44.run(buf146, buf156, arg141_1, arg142_1, arg143_1, buf160, 1, 24576, stream=raw_stream0)
            del arg142_1
            del arg143_1
            assert_size_stride(arg144_1, (192, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8, x_80], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf161 = extern_kernels.convolution(buf160, arg144_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf161, (1, 192, 4, 64), (49152, 1, 12288, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg144_1
            assert_size_stride(arg145_1, (192, ), (1, ), 'input')
            buf162 = buf161; del buf161  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8, x_80, x_81], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42.run(buf162, arg145_1, 49152, stream=raw_stream0)
            del arg145_1
            assert_size_stride(arg146_1, (96, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8, x_80, x_81, x_83], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf163 = extern_kernels.convolution(buf162, arg146_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf163, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg146_1
            del buf162
            assert_size_stride_grouped((arg147_1, arg148_1, arg149_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf164 = buf146; del buf146  # reuse
            buf168 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [group_norm_7, qkv_3, split_3, relu_3, expand_as_3, out_9, out_10, x_79, group_norm_8, x_80, x_81, x_83, x_84, group_norm_9], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45.run(buf164, buf156, arg141_1, buf163, arg147_1, arg148_1, arg149_1, buf168, 1, 24576, stream=raw_stream0)
            del arg141_1
            del arg147_1
            del arg148_1
            del arg149_1
            del buf156
            del buf163
            assert_size_stride(arg150_1, (193, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4], Original ATen: [aten.native_group_norm, aten.convolution]
            buf169 = extern_kernels.convolution(buf168, arg150_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf169, (1, 193, 4, 64), (49408, 1, 12352, 193), torch.float32, 'torch.ops.aten.convolution.default')
            del arg150_1
            assert_size_stride(arg151_1, (193, ), (1, ), 'input')
            buf170 = buf153; del buf153  # reuse
            buf171 = buf152; del buf152  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38.run(buf169, arg151_1, buf170, buf171, 4, 64, stream=raw_stream0)
            buf172 = buf154; del buf154  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, context_scores_8, mul_8, context_vector_4], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39.run(buf169, arg151_1, buf170, buf171, buf172, 384, 64, stream=raw_stream0)
            buf173 = buf168; del buf168  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40.run(buf169, arg151_1, buf172, buf173, 24576, stream=raw_stream0)
            del arg151_1
            del buf169
            assert_size_stride(arg152_1, (96, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf174 = extern_kernels.convolution(buf173, arg152_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf174, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg152_1
            assert_size_stride_grouped((arg153_1, arg154_1, arg155_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf178 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13, x_85, group_norm_10], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44.run(buf164, buf174, arg153_1, arg154_1, arg155_1, buf178, 1, 24576, stream=raw_stream0)
            del arg154_1
            del arg155_1
            assert_size_stride(arg156_1, (192, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13, x_85, group_norm_10, x_86], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf179 = extern_kernels.convolution(buf178, arg156_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf179, (1, 192, 4, 64), (49152, 1, 12288, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg156_1
            assert_size_stride(arg157_1, (192, ), (1, ), 'input')
            buf180 = buf179; del buf179  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13, x_85, group_norm_10, x_86, x_87], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42.run(buf180, arg157_1, 49152, stream=raw_stream0)
            del arg157_1
            assert_size_stride(arg158_1, (96, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13, x_85, group_norm_10, x_86, x_87, x_89], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf181 = extern_kernels.convolution(buf180, arg158_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf181, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg158_1
            del buf180
            assert_size_stride_grouped((arg159_1, arg160_1, arg161_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf182 = buf164; del buf164  # reuse
            buf186 = buf178; del buf178  # reuse
            # Topologically Sorted Source Nodes: [group_norm_9, qkv_4, split_4, relu_4, expand_as_4, out_12, out_13, x_85, group_norm_10, x_86, x_87, x_89, x_90, group_norm_11], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_45.run(buf182, buf174, arg153_1, buf181, arg159_1, arg160_1, arg161_1, buf186, 1, 24576, stream=raw_stream0)
            del arg153_1
            del arg159_1
            del arg160_1
            del arg161_1
            del buf174
            del buf181
            assert_size_stride(arg162_1, (193, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5], Original ATen: [aten.native_group_norm, aten.convolution]
            buf187 = extern_kernels.convolution(buf186, arg162_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf187, (1, 193, 4, 64), (49408, 1, 12352, 193), torch.float32, 'torch.ops.aten.convolution.default')
            del arg162_1
            assert_size_stride(arg163_1, (193, ), (1, ), 'input')
            buf188 = buf171; del buf171  # reuse
            buf189 = buf170; del buf170  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_38.run(buf187, arg163_1, buf188, buf189, 4, 64, stream=raw_stream0)
            buf190 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, context_scores_10, mul_10, context_vector_5], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_39.run(buf187, arg163_1, buf188, buf189, buf190, 384, 64, stream=raw_stream0)
            buf191 = buf186; del buf186  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_40.run(buf187, arg163_1, buf190, buf191, 24576, stream=raw_stream0)
            del arg163_1
            del buf187
            del buf190
            assert_size_stride(arg164_1, (96, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf192 = extern_kernels.convolution(buf191, arg164_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf192, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg164_1
            assert_size_stride_grouped((arg165_1, arg166_1, arg167_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf196 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_44.run(buf182, buf192, arg165_1, arg166_1, arg167_1, buf196, 1, 24576, stream=raw_stream0)
            del arg166_1
            del arg167_1
            assert_size_stride(arg168_1, (192, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12, x_92], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf197 = extern_kernels.convolution(buf196, arg168_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf197, (1, 192, 4, 64), (49152, 1, 12288, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg168_1
            assert_size_stride(arg169_1, (192, ), (1, ), 'input')
            buf198 = buf197; del buf197  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12, x_92, x_93], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_42.run(buf198, arg169_1, 49152, stream=raw_stream0)
            del arg169_1
            assert_size_stride(arg170_1, (96, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12, x_92, x_93, x_95], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf199 = extern_kernels.convolution(buf198, arg170_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf199, (1, 96, 4, 64), (24576, 1, 6144, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg170_1
            del buf198
            assert_size_stride(arg171_1, (96, ), (1, ), 'input')
            buf200 = reinterpret_tensor(buf196, (1, 1, 96, 256), (24576, 256, 256, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [group_norm_11, qkv_5, split_5, relu_5, expand_as_5, out_15, out_16, x_91, group_norm_12, x_92, x_93, x_95, x_96, x_97], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_46.run(buf182, buf192, arg165_1, buf199, arg171_1, buf200, 256, 96, stream=raw_stream0)
            del arg165_1
            del arg171_1
            del buf182
            del buf192
            buf201 = buf111; del buf111  # reuse
            buf202 = buf110; del buf110  # reuse
            # Topologically Sorted Source Nodes: [x_97], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_native_group_norm_47.run(buf200, buf201, buf202, 1, 24576, stream=raw_stream0)
            assert_size_stride_grouped((arg172_1, arg173_1), ((96, ), (96, )), ((1, ), (1, )), 'input')
            buf204 = reinterpret_tensor(buf199, (1, 96, 8, 2, 8, 2), (24576, 256, 32, 16, 2, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [x_97, reshape_6, x_98, x_99], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_group_norm_permute_view_48.run(buf200, buf201, buf202, arg172_1, arg173_1, buf204, 24576, stream=raw_stream0)
            del arg172_1
            del arg173_1
            buf205 = reinterpret_tensor(buf200, (1, 96, 16, 16), (24576, 1, 1536, 96), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [x_97, reshape_6, x_98, x_99, x_100], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_49.run(buf204, buf205, 96, 256, stream=raw_stream0)
            del buf204
            assert_size_stride(arg174_1, (192, 96, 1, 1), (96, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_97, reshape_6, x_98, x_99, x_100], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            buf206 = extern_kernels.convolution(buf205, arg174_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf206, (1, 192, 16, 16), (49152, 1, 3072, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg174_1
            del buf205
            assert_size_stride_grouped((arg175_1, arg176_1, arg177_1, arg178_1), ((192, ), (192, ), (192, ), (192, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf207 = buf206; del buf206  # reuse
            # Topologically Sorted Source Nodes: [x_101], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_35.run(buf207, arg175_1, arg176_1, arg177_1, arg178_1, 49152, stream=raw_stream0)
            del arg175_1
            del arg176_1
            del arg177_1
            del arg178_1
            assert_size_stride(arg179_1, (384, 192, 1, 1), (192, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_101, x_102], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf208 = extern_kernels.convolution(buf207, arg179_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf208, (1, 384, 16, 16), (98304, 1, 6144, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg179_1
            del buf207
            assert_size_stride_grouped((arg180_1, arg181_1, arg182_1, arg183_1), ((384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf209 = buf208; del buf208  # reuse
            buf210 = buf209; del buf209  # reuse
            # Topologically Sorted Source Nodes: [x_103, x_104], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_50.run(buf210, arg180_1, arg181_1, arg182_1, arg183_1, 98304, stream=raw_stream0)
            del arg180_1
            del arg181_1
            del arg182_1
            del arg183_1
            assert_size_stride(arg184_1, (384, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_104, x_105], Original ATen: [aten.silu, aten.convolution]
            buf211 = extern_kernels.convolution(buf210, arg184_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf211, (1, 384, 8, 8), (24576, 1, 3072, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg184_1
            del buf210
            assert_size_stride_grouped((arg185_1, arg186_1, arg187_1, arg188_1), ((384, ), (384, ), (384, ), (384, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf212 = buf211; del buf211  # reuse
            buf213 = buf212; del buf212  # reuse
            # Topologically Sorted Source Nodes: [x_106, x_107], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_51.run(buf213, arg185_1, arg186_1, arg187_1, arg188_1, 24576, stream=raw_stream0)
            del arg185_1
            del arg186_1
            del arg187_1
            del arg188_1
            assert_size_stride(arg189_1, (256, 384, 1, 1), (384, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_107, x_108], Original ATen: [aten.silu, aten.convolution]
            buf214 = extern_kernels.convolution(buf213, arg189_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf214, (1, 256, 8, 8), (16384, 1, 2048, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg189_1
            del buf213
            assert_size_stride_grouped((arg190_1, arg191_1, arg192_1, arg193_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf215 = buf214; del buf214  # reuse
            # Topologically Sorted Source Nodes: [x_109], Original ATen: [aten._native_batch_norm_legit_no_training]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_52.run(buf215, arg190_1, arg191_1, arg192_1, arg193_1, 16384, stream=raw_stream0)
            del arg190_1
            del arg191_1
            del arg192_1
            del arg193_1
            assert_size_stride(arg194_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_109, x_110], Original ATen: [aten._native_batch_norm_legit_no_training, aten.convolution]
            buf216 = extern_kernels.convolution(buf215, arg194_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf216, (1, 256, 8, 8), (16384, 1, 2048, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg194_1
            del buf215
            assert_size_stride_grouped((arg195_1, arg196_1, arg197_1, arg198_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf217 = buf216; del buf216  # reuse
            buf218 = buf217; del buf217  # reuse
            # Topologically Sorted Source Nodes: [x_111, x_112], Original ATen: [aten._native_batch_norm_legit_no_training, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__native_batch_norm_legit_no_training_silu_53.run(buf218, arg195_1, arg196_1, arg197_1, arg198_1, 16384, stream=raw_stream0)
            del arg195_1
            del arg196_1
            del arg197_1
            del arg198_1
            assert_size_stride(arg199_1, (128, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_112, x_113], Original ATen: [aten.silu, aten.convolution]
            buf219 = extern_kernels.convolution(buf218, arg199_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf219, (1, 128, 8, 8), (8192, 1, 1024, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg199_1
            del buf218
            assert_size_stride_grouped((arg200_1, arg201_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf223 = empty_strided_cuda((1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_clone_native_group_norm_permute_view_54.run(buf219, arg200_1, arg201_1, buf223, 1, 8192, stream=raw_stream0)
            del arg200_1
            del arg201_1
            assert_size_stride(arg202_1, (257, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution]
            buf224 = extern_kernels.convolution(buf223, arg202_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf224, (1, 257, 4, 16), (16448, 1, 4112, 257), torch.float32, 'torch.ops.aten.convolution.default')
            del arg202_1
            assert_size_stride(arg203_1, (257, ), (1, ), 'input')
            buf225 = buf189; del buf189  # reuse
            buf226 = buf188; del buf188  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55.run(buf224, arg203_1, buf225, buf226, 4, 16, stream=raw_stream0)
            buf227 = reinterpret_tensor(buf95, (1, 128, 4, 1), (512, 1, 128, 512), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, context_scores_12, mul_12, context_vector_6], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56.run(buf224, arg203_1, buf225, buf226, buf227, 512, 16, stream=raw_stream0)
            buf228 = buf223; del buf223  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57.run(buf224, arg203_1, buf227, buf228, 8192, stream=raw_stream0)
            del arg203_1
            del buf224
            assert_size_stride(arg204_1, (128, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf229 = extern_kernels.convolution(buf228, arg204_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf229, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg204_1
            assert_size_stride_grouped((arg205_1, arg206_1, arg207_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf233 = buf228; del buf228  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_58.run(buf219, buf229, arg205_1, arg206_1, arg207_1, buf233, 1, 8192, stream=raw_stream0)
            del arg206_1
            del arg207_1
            assert_size_stride(arg208_1, (256, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf234 = extern_kernels.convolution(buf233, arg208_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf234, (1, 256, 4, 16), (16384, 1, 4096, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg208_1
            assert_size_stride(arg209_1, (256, ), (1, ), 'input')
            buf235 = buf234; del buf234  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117, x_118], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59.run(buf235, arg209_1, 16384, stream=raw_stream0)
            del arg209_1
            assert_size_stride(arg210_1, (128, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117, x_118, x_120], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf236 = extern_kernels.convolution(buf235, arg210_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf236, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg210_1
            del buf235
            assert_size_stride_grouped((arg211_1, arg212_1, arg213_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf237 = buf229; del buf229  # reuse
            buf241 = buf233; del buf233  # reuse
            # Topologically Sorted Source Nodes: [reshape_8, x_114, x_115, group_norm_14, qkv_6, split_6, relu_6, expand_as_6, out_18, out_19, x_116, group_norm_15, x_117, x_118, x_120, x_121, group_norm_16], Original ATen: [aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_60.run(buf237, buf219, arg205_1, buf236, arg211_1, arg212_1, arg213_1, buf241, 1, 8192, stream=raw_stream0)
            del arg205_1
            del arg211_1
            del arg212_1
            del arg213_1
            del buf219
            del buf236
            assert_size_stride(arg214_1, (257, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7], Original ATen: [aten.native_group_norm, aten.convolution]
            buf242 = extern_kernels.convolution(buf241, arg214_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf242, (1, 257, 4, 16), (16448, 1, 4112, 257), torch.float32, 'torch.ops.aten.convolution.default')
            del arg214_1
            assert_size_stride(arg215_1, (257, ), (1, ), 'input')
            buf243 = buf226; del buf226  # reuse
            buf244 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55.run(buf242, arg215_1, buf243, buf244, 4, 16, stream=raw_stream0)
            buf245 = buf227; del buf227  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, context_scores_14, mul_14, context_vector_7], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56.run(buf242, arg215_1, buf243, buf244, buf245, 512, 16, stream=raw_stream0)
            buf246 = buf241; del buf241  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57.run(buf242, arg215_1, buf245, buf246, 8192, stream=raw_stream0)
            del arg215_1
            del buf242
            assert_size_stride(arg216_1, (128, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf247 = extern_kernels.convolution(buf246, arg216_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf247, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg216_1
            assert_size_stride_grouped((arg217_1, arg218_1, arg219_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf251 = buf246; del buf246  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61.run(buf237, buf247, arg217_1, arg218_1, arg219_1, buf251, 1, 8192, stream=raw_stream0)
            del arg218_1
            del arg219_1
            assert_size_stride(arg220_1, (256, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17, x_123], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf252 = extern_kernels.convolution(buf251, arg220_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf252, (1, 256, 4, 16), (16384, 1, 4096, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg220_1
            assert_size_stride(arg221_1, (256, ), (1, ), 'input')
            buf253 = buf252; del buf252  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17, x_123, x_124], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59.run(buf253, arg221_1, 16384, stream=raw_stream0)
            del arg221_1
            assert_size_stride(arg222_1, (128, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17, x_123, x_124, x_126], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf254 = extern_kernels.convolution(buf253, arg222_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf254, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg222_1
            del buf253
            assert_size_stride_grouped((arg223_1, arg224_1, arg225_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf255 = buf237; del buf237  # reuse
            buf259 = buf251; del buf251  # reuse
            # Topologically Sorted Source Nodes: [group_norm_16, qkv_7, split_7, relu_7, expand_as_7, out_21, out_22, x_122, group_norm_17, x_123, x_124, x_126, x_127, group_norm_18], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_62.run(buf255, buf247, arg217_1, buf254, arg223_1, arg224_1, arg225_1, buf259, 1, 8192, stream=raw_stream0)
            del arg217_1
            del arg223_1
            del arg224_1
            del arg225_1
            del buf247
            del buf254
            assert_size_stride(arg226_1, (257, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8], Original ATen: [aten.native_group_norm, aten.convolution]
            buf260 = extern_kernels.convolution(buf259, arg226_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf260, (1, 257, 4, 16), (16448, 1, 4112, 257), torch.float32, 'torch.ops.aten.convolution.default')
            del arg226_1
            assert_size_stride(arg227_1, (257, ), (1, ), 'input')
            buf261 = buf244; del buf244  # reuse
            buf262 = buf243; del buf243  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, prims.prepare_softmax_online]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_convolution_native_group_norm_permute_prepare_softmax_online_split_with_sizes_view_55.run(buf260, arg227_1, buf261, buf262, 4, 16, stream=raw_stream0)
            buf263 = buf245; del buf245  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, context_scores_16, mul_16, context_vector_8], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten._softmax, aten.mul, aten.sum]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_clone_convolution_mul_native_group_norm_permute_split_with_sizes_sum_view_56.run(buf260, arg227_1, buf261, buf262, buf263, 512, 16, stream=raw_stream0)
            del buf261
            del buf262
            buf264 = buf259; del buf259  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_expand_mul_native_group_norm_permute_relu_split_with_sizes_view_57.run(buf260, arg227_1, buf263, buf264, 8192, stream=raw_stream0)
            del arg227_1
            del buf260
            del buf263
            assert_size_stride(arg228_1, (128, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul]
            buf265 = extern_kernels.convolution(buf264, arg228_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf265, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg228_1
            assert_size_stride_grouped((arg229_1, arg230_1, arg231_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf269 = buf264; del buf264  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_convolution_expand_mul_native_group_norm_relu_split_with_sizes_61.run(buf255, buf265, arg229_1, arg230_1, arg231_1, buf269, 1, 8192, stream=raw_stream0)
            del arg230_1
            del arg231_1
            assert_size_stride(arg232_1, (256, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19, x_129], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add]
            buf270 = extern_kernels.convolution(buf269, arg232_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf270, (1, 256, 4, 16), (16384, 1, 4096, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg232_1
            assert_size_stride(arg233_1, (256, ), (1, ), 'input')
            buf271 = buf270; del buf270  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19, x_129, x_130], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_clone_convolution_expand_mul_native_group_norm_permute_relu_silu_split_with_sizes_view_59.run(buf271, arg233_1, 16384, stream=raw_stream0)
            del arg233_1
            assert_size_stride(arg234_1, (128, 256, 1, 1), (256, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19, x_129, x_130, x_132], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            buf272 = extern_kernels.convolution(buf271, arg234_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf272, (1, 128, 4, 16), (8192, 1, 2048, 128), torch.float32, 'torch.ops.aten.convolution.default')
            del arg234_1
            del buf271
            assert_size_stride(arg235_1, (128, ), (1, ), 'input')
            buf273 = reinterpret_tensor(buf269, (1, 1, 128, 64), (8192, 64, 64, 1), 0); del buf269  # reuse
            # Topologically Sorted Source Nodes: [group_norm_18, qkv_8, split_8, relu_8, expand_as_8, out_24, out_25, x_128, group_norm_19, x_129, x_130, x_132, x_133, x_134], Original ATen: [aten.native_group_norm, aten.convolution, aten.split_with_sizes, aten.relu, aten.expand, aten.mul, aten.add, aten.silu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_convolution_expand_mul_native_group_norm_relu_silu_split_with_sizes_63.run(buf255, buf265, arg229_1, buf272, arg235_1, buf273, 64, 128, stream=raw_stream0)
            del arg229_1
            del arg235_1
            del buf255
            del buf265
            buf274 = buf202; del buf202  # reuse
            buf275 = buf201; del buf201  # reuse
            # Topologically Sorted Source Nodes: [x_134], Original ATen: [aten.native_group_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_native_group_norm_64.run(buf273, buf274, buf275, 1, 8192, stream=raw_stream0)
            assert_size_stride_grouped((arg236_1, arg237_1), ((128, ), (128, )), ((1, ), (1, )), 'input')
            buf277 = reinterpret_tensor(buf272, (1, 128, 4, 2, 4, 2), (8192, 64, 16, 8, 2, 1), 0); del buf272  # reuse
            # Topologically Sorted Source Nodes: [x_134, reshape_10, x_135, x_136], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_group_norm_permute_view_65.run(buf273, buf274, buf275, arg236_1, arg237_1, buf277, 8192, stream=raw_stream0)
            del arg236_1
            del arg237_1
            del buf274
            del buf275
            buf278 = reinterpret_tensor(buf273, (1, 128, 8, 8), (8192, 1, 1024, 128), 0); del buf273  # reuse
            # Topologically Sorted Source Nodes: [x_134, reshape_10, x_135, x_136, x_137], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_convolution_native_group_norm_permute_view_66.run(buf277, buf278, 128, 64, stream=raw_stream0)
            del buf277
            assert_size_stride(arg238_1, (256, 128, 1, 1), (128, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [x_134, reshape_10, x_135, x_136, x_137], Original ATen: [aten.native_group_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.convolution]
            buf279 = extern_kernels.convolution(buf278, arg238_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf279, (1, 256, 8, 8), (16384, 1, 2048, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del arg238_1
            del buf278
            assert_size_stride_grouped((arg239_1, arg240_1, arg241_1, arg242_1), ((256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf280 = reinterpret_tensor(buf90, (1, 256, 1, 1), (256, 1, 256, 256), 0); del buf90  # reuse
            buf281 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten._native_batch_norm_legit_no_training, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__native_batch_norm_legit_no_training_mean_67.run(buf281, buf279, arg239_1, arg240_1, arg241_1, arg242_1, 256, 64, stream=raw_stream0)
            del arg239_1
            del arg240_1
            del arg241_1
            del arg242_1
            del buf279
            assert_size_stride_grouped((arg244_1, arg243_1), ((1000, ), (1000, 256)), ((1, ), (256, 1)), 'input')
            buf282 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_138, x_139, x_140, x_142], Original ATen: [aten._native_batch_norm_legit_no_training, aten.mean, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg244_1, reinterpret_tensor(buf281, (1, 256), (0, 1), 0), reinterpret_tensor(arg243_1, (256, 1000), (1, 256), 0), alpha=1, beta=1, out=buf282)
            del arg243_1
            del arg244_1
            del buf281
        return (buf282, )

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
    arg16_1 = rand_strided((32, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((64, 32, 1, 1), (32, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((64, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((64, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((128, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((64, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((129, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((129, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((64, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((129, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((129, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((64, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((64, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((128, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((256, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((192, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((192, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((96, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((193, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((193, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((96, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((192, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((96, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((193, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((193, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((96, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((192, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((96, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((193, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((193, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((96, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((192, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((96, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((193, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((193, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((96, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((192, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((96, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((192, 96, 1, 1), (96, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((384, 192, 1, 1), (192, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((384, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg186_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg187_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg188_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg189_1 = rand_strided((256, 384, 1, 1), (384, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg190_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg191_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg192_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg193_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg194_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg195_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg196_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg197_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg198_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg199_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg200_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg201_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg202_1 = rand_strided((257, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg203_1 = rand_strided((257, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg204_1 = rand_strided((128, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg205_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg206_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg207_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg208_1 = rand_strided((256, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg209_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg210_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg211_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg212_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg213_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg214_1 = rand_strided((257, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg215_1 = rand_strided((257, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg216_1 = rand_strided((128, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg217_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg218_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg219_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg220_1 = rand_strided((256, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg221_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg222_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg223_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg224_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg225_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg226_1 = rand_strided((257, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg227_1 = rand_strided((257, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg228_1 = rand_strided((128, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg229_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg230_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg231_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg232_1 = rand_strided((256, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg233_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg234_1 = rand_strided((128, 256, 1, 1), (256, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg235_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg236_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg237_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg238_1 = rand_strided((256, 128, 1, 1), (128, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg239_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg240_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg241_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg242_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg243_1 = rand_strided((1000, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg244_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1, arg186_1, arg187_1, arg188_1, arg189_1, arg190_1, arg191_1, arg192_1, arg193_1, arg194_1, arg195_1, arg196_1, arg197_1, arg198_1, arg199_1, arg200_1, arg201_1, arg202_1, arg203_1, arg204_1, arg205_1, arg206_1, arg207_1, arg208_1, arg209_1, arg210_1, arg211_1, arg212_1, arg213_1, arg214_1, arg215_1, arg216_1, arg217_1, arg218_1, arg219_1, arg220_1, arg221_1, arg222_1, arg223_1, arg224_1, arg225_1, arg226_1, arg227_1, arg228_1, arg229_1, arg230_1, arg231_1, arg232_1, arg233_1, arg234_1, arg235_1, arg236_1, arg237_1, arg238_1, arg239_1, arg240_1, arg241_1, arg242_1, arg243_1, arg244_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

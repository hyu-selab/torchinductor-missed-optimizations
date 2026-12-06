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


# kernel path: /workspace/work/survey/cache/lj/cljikx3ln4djvsqg6afwkhgbn73c4nffhzqkpjzryqihgqna4kwl.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[96, 3, 4, 4][48, 16, 4, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf0
triton_poi_fused_convolution_0 = async_compile.triton('triton_poi_fused_convolution_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 36864, 'x': 18432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_0(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 288
    xnumel = 16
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
    tmp0 = tl.load(in_ptr0 + (x2 + 16*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 48*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/r6/cr6upklorkaznmfgqcd2ehddpuz7u2pprhpt4mztlcmhgbip4kob.py
# Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %buf1 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0" = PlaceHolder[target=buf1]
#   %arg1_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf3]
#   %arg3_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %convolution : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   return %getitem_1,%buf3,%add_1
triton_per_fused_convolution_native_layer_norm_permute_1 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 3613824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 96.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 96*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rw/crwjnzgoit3c6g46qtj4y2nhusyenhoahd4kagbzylszffyh5lzu.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_2, input_3, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   input_2 => convolution_1
#   input_3 => permute_2
#   input_4 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_2 => permute_1
# Graph fragment:
#   %buf6 : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0" = PlaceHolder[target=buf6]
#   %arg7_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %getitem_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf8 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf8]
#   %arg8_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg9_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %convolution : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_1, %arg6_1, %arg7_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 96), kwargs = {})
#   %permute_2 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_1, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_2, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg8_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg9_1), kwargs = {})
#   return %getitem_3,%buf8,%add_3
triton_red_fused_convolution_native_layer_norm_permute_2 = async_compile.triton('triton_red_fused_convolution_native_layer_norm_permute_2', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_convolution_native_layer_norm_permute_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1204224, 'r0_': 2409600}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_convolution_native_layer_norm_permute_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 96
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp4_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp4_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tmp0 + tmp1
        tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
        tmp4_mean_next, tmp4_m2_next, tmp4_weight_next = triton_helpers.welford_reduce(
            tmp3, tmp4_mean, tmp4_m2, tmp4_weight, roffset == 0
        )
        tmp4_mean = tl.where(r0_mask & xmask, tmp4_mean_next, tmp4_mean)
        tmp4_m2 = tl.where(r0_mask & xmask, tmp4_m2_next, tmp4_m2)
        tmp4_weight = tl.where(r0_mask & xmask, tmp4_weight_next, tmp4_weight)
    tmp5, tmp6, tmp7 = triton_helpers.welford(tmp4_mean, tmp4_m2, tmp4_weight, 1)
    tmp4 = tmp5[:, None]
    tmp8 = tmp6[:, None]
    tmp9 = tmp7[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp10 = tl.load(in_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp20 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp22 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp12 = tmp10 + tmp11
        tmp13 = tmp12 - tmp4
        tmp14 = tl.full([1, 1], 96.0, tl.float32)
        tmp15 = (tmp8 / tmp14)
        tmp16 = tl.full([1, 1], 1e-06, tl.float32)
        tmp17 = tmp15 + tmp16
        tmp18 = libdevice.rsqrt(tmp17)
        tmp19 = tmp13 * tmp18
        tmp21 = tmp19 * tmp20
        tmp23 = tmp21 + tmp22
        tl.store(out_ptr2 + (r0_1 + 96*x0), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oz/coz6imsoaimrxwhajwjr3v3cm3lt6wa3ctgiasvpppww3463ihor.py
# Topologically Sorted Source Nodes: [input_5, input_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_5 => add_tensor_35, view_1
#   input_6 => add_4, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %arg11_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm_default_35 : Tensor "f32[3136, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %add_tensor_35 : Tensor "f32[3136, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_35), kwargs = {})
#   %view_1 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [1, 56, 56, 384]), kwargs = {})
#   %mul_4 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_1, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_4 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_4), kwargs = {})
#   return %mul_6
triton_poi_fused__unsafe_view_addmm_gelu_3 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2097152}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 14452224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 1204224
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 384)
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


# kernel path: /workspace/work/survey/cache/bs/cbswuxvwuxlwidk65jmkscrq3x6dxjhrugutmwhzpct7nudfzvbl.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_7, input_8, result, result_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_1 => convolution
#   input_7 => add_tensor_34, view_3
#   input_8 => permute_5
#   result => mul_7
#   result_1 => add_5
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_2 => permute_1
# Graph fragment:
#   %arg5_1 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg13_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %mm_default_34 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_1]
#   %convolution : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %add_tensor_34 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg13_1, %mm_default_34), kwargs = {})
#   %view_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [1, 56, 56, 96]), kwargs = {})
#   %permute_5 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_3, [0, 3, 1, 2]), kwargs = {})
#   %mul_7 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg5_1, %permute_5), kwargs = {})
#   %add_5 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %permute_1), kwargs = {})
#   return %add_5
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4817664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 96)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/h3/ch3shwexty6x2kqkxx4xut3bp5yj4ismovcjeod5ufuplsbeqca4.py
# Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_21 => add_tensor_30, view_11
#   input_22 => permute_13
#   result_4 => mul_19
#   result_5 => add_13
#   x_4 => add_14, add_15, mul_20, mul_21, permute_15, rsqrt_4, sub_4, var_mean_4
# Graph fragment:
#   %arg23_1 : Tensor "f32[96, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg31_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %mm_default_30 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_30]
#   %add_9 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0" = PlaceHolder[target=add_9]
#   %getitem_9 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf33 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf33]
#   %arg32_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %arg33_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %add_tensor_30 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, %mm_default_30), kwargs = {})
#   %view_11 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_30, [1, 56, 56, 96]), kwargs = {})
#   %permute_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 3, 1, 2]), kwargs = {})
#   %mul_19 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg23_1, %permute_13), kwargs = {})
#   %add_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %add_9), kwargs = {})
#   %permute_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_13, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_15, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_15, %getitem_9), kwargs = {})
#   %add_14 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_21 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg32_1), kwargs = {})
#   %add_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg33_1), kwargs = {})
#   return %getitem_9,%buf33,%add_15
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_5 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 4818432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 96*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 96, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 96.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 96*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zb/czbv7h4lwkku5yw4lx7jn334topju7bhvla76tnwp2ylgdaoyq7b.py
# Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4, x_5, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_21 => add_tensor_30, view_11
#   input_22 => permute_13
#   input_23 => convolution_4
#   result_4 => mul_19
#   result_5 => add_13
#   x_4 => add_14, add_15, mul_20, mul_21, permute_15, rsqrt_4, sub_4, var_mean_4
#   x_5 => permute_16
# Graph fragment:
#   %arg34_1 : Tensor "f32[192, 96, 2, 2][384, 4, 2, 1]cuda:0" = PlaceHolder[target=arg34_1]
#   %add_tensor_30 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, %mm_default_30), kwargs = {})
#   %view_11 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_30, [1, 56, 56, 96]), kwargs = {})
#   %permute_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 3, 1, 2]), kwargs = {})
#   %mul_19 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg23_1, %permute_13), kwargs = {})
#   %add_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %add_9), kwargs = {})
#   %permute_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_13, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_15, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_15, %getitem_9), kwargs = {})
#   %add_14 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_21 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg32_1), kwargs = {})
#   %add_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg33_1), kwargs = {})
#   %permute_16 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_15, [0, 3, 1, 2]), kwargs = {})
#   %convolution_4 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_16, %arg34_1, %arg35_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf36
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_6 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32768, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 589824, 'x': 147456}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_6(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 18432
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 96)
    y1 = yindex // 96
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask)
    tl.store(out_ptr0 + (y0 + 96*x2 + 384*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oy/coymj7sl4aucu3bbuat7j5jw35vaux6pwejdctyocz3fycb7mg53.py
# Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4, x_5, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_21 => add_tensor_30, view_11
#   input_22 => permute_13
#   input_23 => convolution_4
#   result_4 => mul_19
#   result_5 => add_13
#   x_4 => add_14, add_15, mul_20, mul_21, permute_15, rsqrt_4, sub_4, var_mean_4
#   x_5 => permute_16
# Graph fragment:
#   %buf37 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=buf37]
#   %arg35_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %add_tensor_30 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg31_1, %mm_default_30), kwargs = {})
#   %view_11 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_30, [1, 56, 56, 96]), kwargs = {})
#   %permute_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 3, 1, 2]), kwargs = {})
#   %mul_19 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg23_1, %permute_13), kwargs = {})
#   %add_13 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %add_9), kwargs = {})
#   %permute_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_13, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_15, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_15, %getitem_9), kwargs = {})
#   %add_14 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_21 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg32_1), kwargs = {})
#   %add_15 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg33_1), kwargs = {})
#   %permute_16 : Tensor "f32[1, 96, 56, 56][301056, 1, 5376, 96]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_15, [0, 3, 1, 2]), kwargs = {})
#   %convolution_4 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_16, %arg34_1, %arg35_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_4
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1807104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 192)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dt/cdt5yoorcjica5vgb4m5ckitdh4v4ifpckczwmqalpbq3lrvehwi.py
# Topologically Sorted Source Nodes: [input_24, input_25, input_26], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_24 => convolution_5
#   input_25 => permute_17
#   input_26 => add_16, add_17, mul_22, mul_23, rsqrt_5, sub_5, var_mean_5
# Graph fragment:
#   %buf39 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=buf39]
#   %arg38_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %getitem_11 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_11]
#   %buf41 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf41]
#   %arg39_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg40_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %convolution_5 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_4, %arg37_1, %arg38_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 192), kwargs = {})
#   %permute_17 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_5, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_17, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_17, %getitem_11), kwargs = {})
#   %add_16 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_16,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg39_1), kwargs = {})
#   %add_17 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg40_1), kwargs = {})
#   return %getitem_11,%buf41,%add_17
triton_per_fused_convolution_native_layer_norm_permute_8 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_8', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1808640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 192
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 192.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ow/cowpz3y3rt2hgstpd5cwu6g2vkxzr47bq7b3h5v73eo46vnskazd.py
# Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_27 => add_tensor_29, view_13
#   input_28 => add_18, erf_3, mul_24, mul_25, mul_26
# Graph fragment:
#   %arg42_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %mm_default_29 : Tensor "f32[784, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_tensor_29 : Tensor "f32[784, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, %mm_default_29), kwargs = {})
#   %view_13 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [1, 28, 28, 768]), kwargs = {})
#   %mul_24 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.5), kwargs = {})
#   %mul_25 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, 0.7071067811865476), kwargs = {})
#   %erf_3 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_25,), kwargs = {})
#   %add_18 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_3, 1), kwargs = {})
#   %mul_26 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %add_18), kwargs = {})
#   return %mul_26
triton_poi_fused__unsafe_view_addmm_gelu_9 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1048576}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7228416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_9(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 602112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 768)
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


# kernel path: /workspace/work/survey/cache/lo/cloqbwyhaolfabq7h3xme34ubciqr25cmxg75ov6jqqfufgqqtlz.py
# Topologically Sorted Source Nodes: [input_29, input_30, result_6, result_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_29 => add_tensor_28, view_15
#   input_30 => permute_20
#   result_6 => mul_27
#   result_7 => add_19
# Graph fragment:
#   %arg36_1 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg44_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %mm_default_28 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_28]
#   %convolution_4 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=convolution_4]
#   %add_tensor_28 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg44_1, %mm_default_28), kwargs = {})
#   %view_15 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_28, [1, 28, 28, 192]), kwargs = {})
#   %permute_20 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 3, 1, 2]), kwargs = {})
#   %mul_27 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg36_1, %permute_20), kwargs = {})
#   %add_19 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %convolution_4), kwargs = {})
#   return %add_19
triton_poi_fused__unsafe_view_add_addmm_mul_permute_10 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2409984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 192)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2m/c2m42d2bxqyyqlajn6nyvopciibri64tqgyrewlnmbnzrctrsiw4.py
# Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_43 => add_tensor_24, view_23
#   input_44 => permute_28
#   result_10 => mul_39
#   result_11 => add_27
#   x_7 => add_28, add_29, mul_40, mul_41, permute_30, rsqrt_8, sub_8, var_mean_8
# Graph fragment:
#   %arg54_1 : Tensor "f32[192, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg62_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %mm_default_24 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_24]
#   %add_23 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0" = PlaceHolder[target=add_23]
#   %getitem_17 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_17]
#   %buf66 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf66]
#   %arg63_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %arg64_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %add_tensor_24 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_24), kwargs = {})
#   %view_23 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [1, 28, 28, 192]), kwargs = {})
#   %permute_28 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 3, 1, 2]), kwargs = {})
#   %mul_39 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %permute_28), kwargs = {})
#   %add_27 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %add_23), kwargs = {})
#   %permute_30 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_27, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_30, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_30, %getitem_17), kwargs = {})
#   %add_28 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-06), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_41 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %arg63_1), kwargs = {})
#   %add_29 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %arg64_1), kwargs = {})
#   return %getitem_17,%buf66,%add_29
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_11 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2411520}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
    r0_numel = 192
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
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 192.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/g4/cg4gixedqudhfgjjxf7l6si6yazwfvuybg3qlxkomwkud5gomule.py
# Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7, x_8, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_43 => add_tensor_24, view_23
#   input_44 => permute_28
#   input_45 => convolution_8
#   result_10 => mul_39
#   result_11 => add_27
#   x_7 => add_28, add_29, mul_40, mul_41, permute_30, rsqrt_8, sub_8, var_mean_8
#   x_8 => permute_31
# Graph fragment:
#   %arg65_1 : Tensor "f32[384, 192, 2, 2][768, 4, 2, 1]cuda:0" = PlaceHolder[target=arg65_1]
#   %add_tensor_24 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_24), kwargs = {})
#   %view_23 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [1, 28, 28, 192]), kwargs = {})
#   %permute_28 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 3, 1, 2]), kwargs = {})
#   %mul_39 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %permute_28), kwargs = {})
#   %add_27 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %add_23), kwargs = {})
#   %permute_30 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_27, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_30, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_30, %getitem_17), kwargs = {})
#   %add_28 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-06), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_41 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %arg63_1), kwargs = {})
#   %add_29 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %arg64_1), kwargs = {})
#   %permute_31 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_29, [0, 3, 1, 2]), kwargs = {})
#   %convolution_8 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_31, %arg65_1, %arg66_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf69
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_12 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 131072, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2DWithYZOverflow', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 2359296, 'x': 589824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_12(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 73728
    xnumel = 4
    yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 192)
    y1 = yindex // 192
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 192*x2 + 768*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kp/ckp3uxmja6fnzqhucbfisq32tkowu4blqjglvd5h7gvii3gvhb4i.py
# Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7, x_8, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_43 => add_tensor_24, view_23
#   input_44 => permute_28
#   input_45 => convolution_8
#   result_10 => mul_39
#   result_11 => add_27
#   x_7 => add_28, add_29, mul_40, mul_41, permute_30, rsqrt_8, sub_8, var_mean_8
#   x_8 => permute_31
# Graph fragment:
#   %buf70 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=buf70]
#   %arg66_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %add_tensor_24 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_24), kwargs = {})
#   %view_23 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [1, 28, 28, 192]), kwargs = {})
#   %permute_28 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_23, [0, 3, 1, 2]), kwargs = {})
#   %mul_39 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %permute_28), kwargs = {})
#   %add_27 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %add_23), kwargs = {})
#   %permute_30 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_27, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_30, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_30, %getitem_17), kwargs = {})
#   %add_28 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-06), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_28,), kwargs = {})
#   %mul_40 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_41 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_40, %arg63_1), kwargs = {})
#   %add_29 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_41, %arg64_1), kwargs = {})
#   %permute_31 : Tensor "f32[1, 192, 28, 28][150528, 1, 5376, 192]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_29, [0, 3, 1, 2]), kwargs = {})
#   %convolution_8 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_31, %arg65_1, %arg66_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_8
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_13 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 904704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_13(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 384)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/z7/cz7o5exlfjn7so5pt3kqwx3wvj2g6jrxf3ha27phrgyjtjypkkyu.py
# Topologically Sorted Source Nodes: [input_46, input_47, input_48], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_46 => convolution_9
#   input_47 => permute_32
#   input_48 => add_30, add_31, mul_42, mul_43, rsqrt_9, sub_9, var_mean_9
# Graph fragment:
#   %buf72 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=buf72]
#   %arg69_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg69_1]
#   %getitem_19 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_19]
#   %buf74 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf74]
#   %arg70_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg71_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %convolution_9 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_8, %arg68_1, %arg69_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 384), kwargs = {})
#   %permute_32 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_32, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_9 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_32, %getitem_19), kwargs = {})
#   %add_30 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_18, 1e-06), kwargs = {})
#   %rsqrt_9 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_30,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %rsqrt_9), kwargs = {})
#   %mul_43 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg70_1), kwargs = {})
#   %add_31 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg71_1), kwargs = {})
#   return %getitem_19,%buf74,%add_31
triton_per_fused_convolution_native_layer_norm_permute_14 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 907776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 384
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 384.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 384*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ux/cuxwxrz3ld2tyikuk24w4i2ihfu3qry4ca43warqp6aangdtxf3n.py
# Topologically Sorted Source Nodes: [input_49, input_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_49 => add_tensor_23, view_25
#   input_50 => add_32, erf_6, mul_44, mul_45, mul_46
# Graph fragment:
#   %arg73_1 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_23 : Tensor "f32[196, 1536][1536, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %add_tensor_23 : Tensor "f32[196, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_23), kwargs = {})
#   %view_25 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_23, [1, 14, 14, 1536]), kwargs = {})
#   %mul_44 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, 0.5), kwargs = {})
#   %mul_45 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_25, 0.7071067811865476), kwargs = {})
#   %erf_6 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_45,), kwargs = {})
#   %add_32 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_6, 1), kwargs = {})
#   %mul_46 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %add_32), kwargs = {})
#   return %mul_46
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3618816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_15(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1536)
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


# kernel path: /workspace/work/survey/cache/yn/cynirg4eu7vjj47fjim3yv3wzacesxglyear5pnuaw66mzd2ajmq.py
# Topologically Sorted Source Nodes: [input_51, input_52, result_12, result_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_51 => add_tensor_22, view_27
#   input_52 => permute_35
#   result_12 => mul_47
#   result_13 => add_33
# Graph fragment:
#   %arg67_1 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg67_1]
#   %arg75_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %mm_default_22 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_22]
#   %convolution_8 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=convolution_8]
#   %add_tensor_22 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg75_1, %mm_default_22), kwargs = {})
#   %view_27 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 14, 14, 384]), kwargs = {})
#   %permute_35 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_27, [0, 3, 1, 2]), kwargs = {})
#   %mul_47 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg67_1, %permute_35), kwargs = {})
#   %add_33 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %convolution_8), kwargs = {})
#   return %add_33
triton_poi_fused__unsafe_view_add_addmm_mul_permute_16 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1207296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 384)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ag/cag2lk5brwdhxh6buap3zmoh2dfx3gcvrfw473xdkb2nr5am4o4c.py
# Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_107 => add_tensor_6, view_59
#   input_108 => permute_67
#   result_28 => mul_95
#   result_29 => add_65
#   x_10 => add_66, add_67, mul_96, mul_97, permute_69, rsqrt_18, sub_18, var_mean_18
# Graph fragment:
#   %arg139_1 : Tensor "f32[384, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg139_1]
#   %arg147_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg147_1]
#   %mm_default_6 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %add_61 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0" = PlaceHolder[target=add_61]
#   %getitem_37 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_37]
#   %buf153 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf153]
#   %arg148_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg148_1]
#   %arg149_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %add_tensor_6 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg147_1, %mm_default_6), kwargs = {})
#   %view_59 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 14, 14, 384]), kwargs = {})
#   %permute_67 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_59, [0, 3, 1, 2]), kwargs = {})
#   %mul_95 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg139_1, %permute_67), kwargs = {})
#   %add_65 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %add_61), kwargs = {})
#   %permute_69 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_65, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_69, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_69, %getitem_37), kwargs = {})
#   %add_66 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_96 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_97 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %arg148_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %arg149_1), kwargs = {})
#   return %getitem_37,%buf153,%add_67
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_17 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1210368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 384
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
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 384.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 384*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/kz/ckzt3kz3dxn3xm5fvg5eb73n6hjhx62mbso4lvt3h2bvwkbpa74d.py
# Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10, x_11, input_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_107 => add_tensor_6, view_59
#   input_108 => permute_67
#   input_109 => convolution_18
#   result_28 => mul_95
#   result_29 => add_65
#   x_10 => add_66, add_67, mul_96, mul_97, permute_69, rsqrt_18, sub_18, var_mean_18
#   x_11 => permute_70
# Graph fragment:
#   %arg150_1 : Tensor "f32[768, 384, 2, 2][1536, 4, 2, 1]cuda:0" = PlaceHolder[target=arg150_1]
#   %add_tensor_6 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg147_1, %mm_default_6), kwargs = {})
#   %view_59 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 14, 14, 384]), kwargs = {})
#   %permute_67 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_59, [0, 3, 1, 2]), kwargs = {})
#   %mul_95 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg139_1, %permute_67), kwargs = {})
#   %add_65 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %add_61), kwargs = {})
#   %permute_69 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_65, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_69, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_69, %getitem_37), kwargs = {})
#   %add_66 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_96 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_97 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %arg148_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %arg149_1), kwargs = {})
#   %permute_70 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_67, [0, 3, 1, 2]), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_70, %arg150_1, %arg151_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf156
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_18 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 524288, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2DWithYZOverflow', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 9437184, 'x': 2359296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_18(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 294912
    xnumel = 4
    yoffset = (tl.program_id(1) + tl.program_id(2) * tl.num_programs(1)) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 384)
    y1 = yindex // 384
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 384*x2 + 1536*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/aj/cajqnkigtpbwojntkt7zua354flkwkh6tsvswwbaodxd2uydhuek.py
# Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10, x_11, input_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_107 => add_tensor_6, view_59
#   input_108 => permute_67
#   input_109 => convolution_18
#   result_28 => mul_95
#   result_29 => add_65
#   x_10 => add_66, add_67, mul_96, mul_97, permute_69, rsqrt_18, sub_18, var_mean_18
#   x_11 => permute_70
# Graph fragment:
#   %buf157 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0" = PlaceHolder[target=buf157]
#   %arg151_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %add_tensor_6 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg147_1, %mm_default_6), kwargs = {})
#   %view_59 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 14, 14, 384]), kwargs = {})
#   %permute_67 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_59, [0, 3, 1, 2]), kwargs = {})
#   %mul_95 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg139_1, %permute_67), kwargs = {})
#   %add_65 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_95, %add_61), kwargs = {})
#   %permute_69 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_65, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_69, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_69, %getitem_37), kwargs = {})
#   %add_66 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_36, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_96 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_97 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %arg148_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %arg149_1), kwargs = {})
#   %permute_70 : Tensor "f32[1, 384, 14, 14][75264, 1, 5376, 384]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_67, [0, 3, 1, 2]), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_70, %arg150_1, %arg151_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_18
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_19 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_19', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 454656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_19(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 768)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fy/cfyjxbjxle7eietibzv2dtfu6opybdiqjjyh4vjilv3cjpv6fkd3.py
# Topologically Sorted Source Nodes: [input_110, input_111, input_112], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_110 => convolution_19
#   input_111 => permute_71
#   input_112 => add_68, add_69, mul_98, mul_99, rsqrt_19, sub_19, var_mean_19
# Graph fragment:
#   %buf159 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0" = PlaceHolder[target=buf159]
#   %arg154_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg154_1]
#   %getitem_39 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_39]
#   %buf161 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf161]
#   %arg155_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %arg156_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %convolution_19 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_18, %arg153_1, %arg154_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 768), kwargs = {})
#   %permute_71 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_19, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_71, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_71, %getitem_39), kwargs = {})
#   %add_68 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_38, 1e-06), kwargs = {})
#   %rsqrt_19 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_98 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
#   %mul_99 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_98, %arg155_1), kwargs = {})
#   %add_69 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_99, %arg156_1), kwargs = {})
#   return %getitem_39,%buf161,%add_69
triton_per_fused_convolution_native_layer_norm_permute_20 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 460800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 768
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 768.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3k/c3kzkg323n3rnjrq2uisttldcmmn3gxwqkmktf5ownekz3cs2xt3.py
# Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_113 => add_tensor_5, view_61
#   input_114 => add_70, erf_15, mul_100, mul_101, mul_102
# Graph fragment:
#   %arg158_1 : Tensor "f32[3072][1]cuda:0" = PlaceHolder[target=arg158_1]
#   %mm_default_5 : Tensor "f32[49, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %add_tensor_5 : Tensor "f32[49, 3072][3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg158_1, %mm_default_5), kwargs = {})
#   %view_61 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 7, 7, 3072]), kwargs = {})
#   %mul_100 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_61, 0.5), kwargs = {})
#   %mul_101 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_61, 0.7071067811865476), kwargs = {})
#   %erf_15 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_101,), kwargs = {})
#   %add_70 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_15, 1), kwargs = {})
#   %mul_102 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_100, %add_70), kwargs = {})
#   return %mul_102
triton_poi_fused__unsafe_view_addmm_gelu_21 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_21', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_21', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1818624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_21(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 3072)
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


# kernel path: /workspace/work/survey/cache/54/c54uts5hk45kkw5scddpiz3iu522etckvwnt5txkkcf65fiiivxr.py
# Topologically Sorted Source Nodes: [input_115, input_116, result_30, result_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_115 => add_tensor_4, view_63
#   input_116 => permute_74
#   result_30 => mul_103
#   result_31 => add_71
# Graph fragment:
#   %arg152_1 : Tensor "f32[768, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg152_1]
#   %arg160_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg160_1]
#   %mm_default_4 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %convolution_18 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0" = PlaceHolder[target=convolution_18]
#   %add_tensor_4 : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg160_1, %mm_default_4), kwargs = {})
#   %view_63 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 7, 7, 768]), kwargs = {})
#   %permute_74 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_63, [0, 3, 1, 2]), kwargs = {})
#   %mul_103 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg152_1, %permute_74), kwargs = {})
#   %add_71 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_103, %convolution_18), kwargs = {})
#   return %add_71
triton_poi_fused__unsafe_view_add_addmm_mul_permute_22 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 608256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_22(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 768)
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp5 = tl.load(in_ptr2 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6o/c6oojxro6dvj7yqqhwddxjblyqz36x35tsfixel64ru7jxi2s24z.py
# Topologically Sorted Source Nodes: [input_129, input_130, result_34, result_35, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.mean]
# Source node to ATen node mapping:
#   input_129 => add_tensor, view_71
#   input_130 => permute_82
#   result_34 => mul_115
#   result_35 => add_79
#   x_12 => mean
# Graph fragment:
#   %arg170_1 : Tensor "f32[768, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg170_1]
#   %arg178_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg178_1]
#   %mm_default : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_75 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0" = PlaceHolder[target=add_75]
#   %buf185 : Tensor "f32[1, 768, 1, 1][768, 1, 768, 768]cuda:0" = PlaceHolder[target=buf185]
#   %add_tensor : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg178_1, %mm_default), kwargs = {})
#   %view_71 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 7, 7, 768]), kwargs = {})
#   %permute_82 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %mul_115 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg170_1, %permute_82), kwargs = {})
#   %add_79 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_115, %add_75), kwargs = {})
#   %mean : Tensor "f32[1, 768, 1, 1][768, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_79, [-1, -2], True), kwargs = {})
#   return %buf185,%mean
triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_23 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_23', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 313344, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 768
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0 + 768*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (x0 + 768*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 * tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 49.0, tl.float32)
    tmp12 = (tmp10 / tmp11)
    tl.store(in_out_ptr0 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/at/catnqls5a2zhn556ino6owi56lg7aqzaegypzyj3bgea4msl24dm.py
# Topologically Sorted Source Nodes: [x_12, x_13, x_14], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_12 => as_strided
#   x_13 => permute_83
#   x_14 => add_80, add_81, mul_116, mul_117, rsqrt_22, sub_22, var_mean_22
# Graph fragment:
#   %mean : Tensor "f32[1, 768, 1, 1][768, 1, 1, 1]cuda:0" = PlaceHolder[target=mean]
#   %getitem_45 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_45]
#   %buf188 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf188]
#   %arg179_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg179_1]
#   %arg180_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg180_1]
#   %as_strided : Tensor "f32[1, 768, 1, 1][768, 1, 768, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.as_strided.default](args = (%mean, [1, 768, 1, 1], [768, 1, 768, 768]), kwargs = {})
#   %permute_83 : Tensor "f32[1, 1, 1, 768][768, 768, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%as_strided, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_22 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_83, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_22 : Tensor "f32[1, 1, 1, 768][768, 768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_83, %getitem_45), kwargs = {})
#   %add_80 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_44, 1e-06), kwargs = {})
#   %rsqrt_22 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_80,), kwargs = {})
#   %mul_116 : Tensor "f32[1, 1, 1, 768][768, 768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %rsqrt_22), kwargs = {})
#   %mul_117 : Tensor "f32[1, 1, 1, 768][768, 768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_116, %arg179_1), kwargs = {})
#   %add_81 : Tensor "f32[1, 1, 1, 768][768, 768, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_117, %arg180_1), kwargs = {})
#   return %getitem_45,%buf188,%add_81
triton_per_fused_as_strided_native_layer_norm_permute_24 = async_compile.triton('triton_per_fused_as_strided_native_layer_norm_permute_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_as_strided_native_layer_norm_permute_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 15360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_as_strided_native_layer_norm_permute_24(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 768
    R0_BLOCK: tl.constexpr = 1024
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
    tmp23 = tl.load(in_ptr0 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 768.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-06, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(in_out_ptr0 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp26, r0_mask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1 = args
        args.clear()
        assert_size_stride(arg0_1, (96, 3, 4, 4), (48, 16, 4, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((96, 3, 4, 4), (48, 1, 12, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg0_1, buf0, 288, 16, stream=raw_stream0)
            del arg0_1
            assert_size_stride(arg2_1, (1, 3, 224, 224), (3, 1, 672, 3), 'input')
            arg2_1 = copy_if_misaligned(arg2_1)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf1 = extern_kernels.convolution(arg2_1, buf0, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf1, (1, 96, 56, 56), (301056, 1, 5376, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg2_1
            del buf0
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf5 = reinterpret_tensor(buf1, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf1  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_1.run(buf5, arg1_1, arg3_1, arg4_1, 3136, 96, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            assert_size_stride(arg6_1, (96, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf6 = extern_kernels.convolution(reinterpret_tensor(buf5, (1, 96, 56, 56), (0, 1, 5376, 96), 0), arg6_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf6, (1, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg6_1
            assert_size_stride_grouped((arg7_1, arg8_1, arg9_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf10 = empty_strided_cuda((1, 56, 56, 96), (301056, 5376, 96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_2, input_3, input_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_convolution_native_layer_norm_permute_2.run(buf6, arg7_1, arg8_1, arg9_1, buf10, 3136, 96, stream=raw_stream0)
            del arg7_1
            del arg8_1
            del arg9_1
            del buf6
            assert_size_stride(arg10_1, (384, 96), (96, 1), 'input')
            buf11 = empty_strided_cuda((3136, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_2, input_3, input_4, input_5], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf10, (3136, 96), (96, 1), 0), reinterpret_tensor(arg10_1, (96, 384), (1, 96), 0), out=buf11)
            del arg10_1
            del buf10
            assert_size_stride(arg11_1, (384, ), (1, ), 'input')
            buf12 = reinterpret_tensor(buf11, (1, 56, 56, 384), (1204224, 21504, 384, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [input_5, input_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf12, arg11_1, 1204224, stream=raw_stream0)
            del arg11_1
            assert_size_stride(arg12_1, (96, 384), (384, 1), 'input')
            buf13 = empty_strided_cuda((3136, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_5, input_6, input_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf12, (3136, 384), (384, 1), 0), reinterpret_tensor(arg12_1, (384, 96), (1, 384), 0), out=buf13)
            del arg12_1
            assert_size_stride_grouped((arg5_1, arg13_1), ((96, 1, 1), (96, )), ((1, 1, 1), (1, )), 'input')
            buf14 = reinterpret_tensor(buf13, (1, 96, 56, 56), (301056, 1, 5376, 96), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, input_7, input_8, result, result_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4.run(buf14, arg5_1, arg13_1, buf5, 301056, stream=raw_stream0)
            del arg13_1
            del arg5_1
            del buf5
            assert_size_stride(arg15_1, (96, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_9], Original ATen: [aten.convolution]
            buf15 = extern_kernels.convolution(buf14, arg15_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf15, (1, 96, 56, 56), (301056, 1, 5376, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg15_1
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf19 = reinterpret_tensor(buf15, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [input_9, input_10, input_11], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_1.run(buf19, arg16_1, arg17_1, arg18_1, 3136, 96, stream=raw_stream0)
            del arg16_1
            del arg17_1
            del arg18_1
            assert_size_stride(arg19_1, (384, 96), (96, 1), 'input')
            buf20 = reinterpret_tensor(buf12, (3136, 384), (384, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [input_9, input_10, input_11, input_12], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (3136, 96), (96, 1), 0), reinterpret_tensor(arg19_1, (96, 384), (1, 96), 0), out=buf20)
            del arg19_1
            del buf19
            assert_size_stride(arg20_1, (384, ), (1, ), 'input')
            buf21 = reinterpret_tensor(buf20, (1, 56, 56, 384), (1204224, 21504, 384, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [input_12, input_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf21, arg20_1, 1204224, stream=raw_stream0)
            del arg20_1
            assert_size_stride(arg21_1, (96, 384), (384, 1), 'input')
            buf22 = empty_strided_cuda((3136, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_12, input_13, input_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf21, (3136, 384), (384, 1), 0), reinterpret_tensor(arg21_1, (384, 96), (1, 384), 0), out=buf22)
            del arg21_1
            assert_size_stride_grouped((arg14_1, arg22_1), ((96, 1, 1), (96, )), ((1, 1, 1), (1, )), 'input')
            buf23 = reinterpret_tensor(buf22, (1, 96, 56, 56), (301056, 1, 5376, 96), 0); del buf22  # reuse
            # Topologically Sorted Source Nodes: [input_14, input_15, result_2, result_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_4.run(buf23, arg14_1, arg22_1, buf14, 301056, stream=raw_stream0)
            del arg14_1
            del arg22_1
            del buf14
            assert_size_stride(arg24_1, (96, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_16], Original ATen: [aten.convolution]
            buf24 = extern_kernels.convolution(buf23, arg24_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=96, bias=None)
            assert_tensor_metadata(buf24, (1, 96, 56, 56), (301056, 1, 5376, 96), torch.float32, 'torch.ops.aten.convolution.default')
            del arg24_1
            assert_size_stride_grouped((arg25_1, arg26_1, arg27_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf28 = reinterpret_tensor(buf24, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf24  # reuse
            # Topologically Sorted Source Nodes: [input_16, input_17, input_18], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_1.run(buf28, arg25_1, arg26_1, arg27_1, 3136, 96, stream=raw_stream0)
            del arg25_1
            del arg26_1
            del arg27_1
            assert_size_stride(arg28_1, (384, 96), (96, 1), 'input')
            buf29 = reinterpret_tensor(buf21, (3136, 384), (384, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [input_16, input_17, input_18, input_19], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf28, (3136, 96), (96, 1), 0), reinterpret_tensor(arg28_1, (96, 384), (1, 96), 0), out=buf29)
            del arg28_1
            del buf28
            assert_size_stride(arg29_1, (384, ), (1, ), 'input')
            buf30 = reinterpret_tensor(buf29, (1, 56, 56, 384), (1204224, 21504, 384, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_3.run(buf30, arg29_1, 1204224, stream=raw_stream0)
            del arg29_1
            assert_size_stride(arg30_1, (96, 384), (384, 1), 'input')
            buf31 = empty_strided_cuda((3136, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_19, input_20, input_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf30, (3136, 384), (384, 1), 0), reinterpret_tensor(arg30_1, (384, 96), (1, 384), 0), out=buf31)
            del arg30_1
            del buf30
            assert_size_stride_grouped((arg23_1, arg31_1, arg32_1, arg33_1), ((96, 1, 1), (96, ), (96, ), (96, )), ((1, 1, 1), (1, ), (1, ), (1, )), 'input')
            buf35 = reinterpret_tensor(buf31, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_5.run(buf35, arg23_1, arg31_1, buf23, arg32_1, arg33_1, 3136, 96, stream=raw_stream0)
            del arg23_1
            del arg31_1
            del arg32_1
            del arg33_1
            del buf23
            assert_size_stride(arg34_1, (192, 96, 2, 2), (384, 4, 2, 1), 'input')
            buf36 = empty_strided_cuda((192, 96, 2, 2), (384, 1, 192, 96), torch.float32)
            # Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4, x_5, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_6.run(arg34_1, buf36, 18432, 4, stream=raw_stream0)
            del arg34_1
            # Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4, x_5, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            buf37 = extern_kernels.convolution(reinterpret_tensor(buf35, (1, 96, 56, 56), (0, 1, 5376, 96), 0), buf36, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf37, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del buf36
            assert_size_stride(arg35_1, (192, ), (1, ), 'input')
            buf38 = buf37; del buf37  # reuse
            # Topologically Sorted Source Nodes: [input_21, input_22, result_4, result_5, x_4, x_5, input_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7.run(buf38, arg35_1, 150528, stream=raw_stream0)
            del arg35_1
            assert_size_stride(arg37_1, (192, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_24], Original ATen: [aten.convolution]
            buf39 = extern_kernels.convolution(buf38, arg37_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf39, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg37_1
            assert_size_stride_grouped((arg38_1, arg39_1, arg40_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf43 = reinterpret_tensor(buf39, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [input_24, input_25, input_26], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_8.run(buf43, arg38_1, arg39_1, arg40_1, 784, 192, stream=raw_stream0)
            del arg38_1
            del arg39_1
            del arg40_1
            assert_size_stride(arg41_1, (768, 192), (192, 1), 'input')
            buf44 = empty_strided_cuda((784, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_24, input_25, input_26, input_27], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf43, (784, 192), (192, 1), 0), reinterpret_tensor(arg41_1, (192, 768), (1, 192), 0), out=buf44)
            del arg41_1
            assert_size_stride(arg42_1, (768, ), (1, ), 'input')
            buf45 = reinterpret_tensor(buf44, (1, 28, 28, 768), (602112, 21504, 768, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [input_27, input_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf45, arg42_1, 602112, stream=raw_stream0)
            del arg42_1
            assert_size_stride(arg43_1, (192, 768), (768, 1), 'input')
            buf46 = reinterpret_tensor(buf43, (784, 192), (192, 1), 0); del buf43  # reuse
            # Topologically Sorted Source Nodes: [input_27, input_28, input_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf45, (784, 768), (768, 1), 0), reinterpret_tensor(arg43_1, (768, 192), (1, 768), 0), out=buf46)
            del arg43_1
            assert_size_stride_grouped((arg36_1, arg44_1), ((192, 1, 1), (192, )), ((1, 1, 1), (1, )), 'input')
            buf47 = reinterpret_tensor(buf46, (1, 192, 28, 28), (150528, 1, 5376, 192), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30, result_6, result_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_10.run(buf47, arg36_1, arg44_1, buf38, 150528, stream=raw_stream0)
            del arg36_1
            del arg44_1
            del buf38
            assert_size_stride(arg46_1, (192, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_31], Original ATen: [aten.convolution]
            buf48 = extern_kernels.convolution(buf47, arg46_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf48, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg46_1
            assert_size_stride_grouped((arg47_1, arg48_1, arg49_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf52 = reinterpret_tensor(buf48, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf48  # reuse
            # Topologically Sorted Source Nodes: [input_31, input_32, input_33], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_8.run(buf52, arg47_1, arg48_1, arg49_1, 784, 192, stream=raw_stream0)
            del arg47_1
            del arg48_1
            del arg49_1
            assert_size_stride(arg50_1, (768, 192), (192, 1), 'input')
            buf53 = reinterpret_tensor(buf45, (784, 768), (768, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [input_31, input_32, input_33, input_34], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf52, (784, 192), (192, 1), 0), reinterpret_tensor(arg50_1, (192, 768), (1, 192), 0), out=buf53)
            del arg50_1
            assert_size_stride(arg51_1, (768, ), (1, ), 'input')
            buf54 = reinterpret_tensor(buf53, (1, 28, 28, 768), (602112, 21504, 768, 1), 0); del buf53  # reuse
            # Topologically Sorted Source Nodes: [input_34, input_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf54, arg51_1, 602112, stream=raw_stream0)
            del arg51_1
            assert_size_stride(arg52_1, (192, 768), (768, 1), 'input')
            buf55 = reinterpret_tensor(buf52, (784, 192), (192, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [input_34, input_35, input_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf54, (784, 768), (768, 1), 0), reinterpret_tensor(arg52_1, (768, 192), (1, 768), 0), out=buf55)
            del arg52_1
            assert_size_stride_grouped((arg45_1, arg53_1), ((192, 1, 1), (192, )), ((1, 1, 1), (1, )), 'input')
            buf56 = reinterpret_tensor(buf55, (1, 192, 28, 28), (150528, 1, 5376, 192), 0); del buf55  # reuse
            # Topologically Sorted Source Nodes: [input_36, input_37, result_8, result_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_10.run(buf56, arg45_1, arg53_1, buf47, 150528, stream=raw_stream0)
            del arg45_1
            del arg53_1
            del buf47
            assert_size_stride(arg55_1, (192, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_38], Original ATen: [aten.convolution]
            buf57 = extern_kernels.convolution(buf56, arg55_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=192, bias=None)
            assert_tensor_metadata(buf57, (1, 192, 28, 28), (150528, 1, 5376, 192), torch.float32, 'torch.ops.aten.convolution.default')
            del arg55_1
            assert_size_stride_grouped((arg56_1, arg57_1, arg58_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf61 = reinterpret_tensor(buf57, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [input_38, input_39, input_40], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_8.run(buf61, arg56_1, arg57_1, arg58_1, 784, 192, stream=raw_stream0)
            del arg56_1
            del arg57_1
            del arg58_1
            assert_size_stride(arg59_1, (768, 192), (192, 1), 'input')
            buf62 = reinterpret_tensor(buf54, (784, 768), (768, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [input_38, input_39, input_40, input_41], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf61, (784, 192), (192, 1), 0), reinterpret_tensor(arg59_1, (192, 768), (1, 192), 0), out=buf62)
            del arg59_1
            assert_size_stride(arg60_1, (768, ), (1, ), 'input')
            buf63 = reinterpret_tensor(buf62, (1, 28, 28, 768), (602112, 21504, 768, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [input_41, input_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_9.run(buf63, arg60_1, 602112, stream=raw_stream0)
            del arg60_1
            assert_size_stride(arg61_1, (192, 768), (768, 1), 'input')
            buf64 = reinterpret_tensor(buf61, (784, 192), (192, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [input_41, input_42, input_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf63, (784, 768), (768, 1), 0), reinterpret_tensor(arg61_1, (768, 192), (1, 768), 0), out=buf64)
            del arg61_1
            del buf63
            assert_size_stride_grouped((arg54_1, arg62_1, arg63_1, arg64_1), ((192, 1, 1), (192, ), (192, ), (192, )), ((1, 1, 1), (1, ), (1, ), (1, )), 'input')
            buf68 = reinterpret_tensor(buf64, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_11.run(buf68, arg54_1, arg62_1, buf56, arg63_1, arg64_1, 784, 192, stream=raw_stream0)
            del arg54_1
            del arg62_1
            del arg63_1
            del arg64_1
            del buf56
            assert_size_stride(arg65_1, (384, 192, 2, 2), (768, 4, 2, 1), 'input')
            buf69 = empty_strided_cuda((384, 192, 2, 2), (768, 1, 384, 192), torch.float32)
            # Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7, x_8, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_12.run(arg65_1, buf69, 73728, 4, stream=raw_stream0)
            del arg65_1
            # Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7, x_8, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            buf70 = extern_kernels.convolution(reinterpret_tensor(buf68, (1, 192, 28, 28), (0, 1, 5376, 192), 0), buf69, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf70, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del buf69
            assert_size_stride(arg66_1, (384, ), (1, ), 'input')
            buf71 = buf70; del buf70  # reuse
            # Topologically Sorted Source Nodes: [input_43, input_44, result_10, result_11, x_7, x_8, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_13.run(buf71, arg66_1, 75264, stream=raw_stream0)
            del arg66_1
            assert_size_stride(arg68_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_46], Original ATen: [aten.convolution]
            buf72 = extern_kernels.convolution(buf71, arg68_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf72, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg68_1
            assert_size_stride_grouped((arg69_1, arg70_1, arg71_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf76 = reinterpret_tensor(buf72, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf72  # reuse
            # Topologically Sorted Source Nodes: [input_46, input_47, input_48], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf76, arg69_1, arg70_1, arg71_1, 196, 384, stream=raw_stream0)
            del arg69_1
            del arg70_1
            del arg71_1
            assert_size_stride(arg72_1, (1536, 384), (384, 1), 'input')
            buf77 = reinterpret_tensor(buf35, (196, 1536), (1536, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [input_46, input_47, input_48, input_49], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf76, (196, 384), (384, 1), 0), reinterpret_tensor(arg72_1, (384, 1536), (1, 384), 0), out=buf77)
            del arg72_1
            assert_size_stride(arg73_1, (1536, ), (1, ), 'input')
            buf78 = reinterpret_tensor(buf77, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf77  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf78, arg73_1, 301056, stream=raw_stream0)
            del arg73_1
            assert_size_stride(arg74_1, (384, 1536), (1536, 1), 'input')
            buf79 = reinterpret_tensor(buf76, (196, 384), (384, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_50, input_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf78, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg74_1, (1536, 384), (1, 1536), 0), out=buf79)
            del arg74_1
            assert_size_stride_grouped((arg67_1, arg75_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf80 = reinterpret_tensor(buf79, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [input_51, input_52, result_12, result_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf80, arg67_1, arg75_1, buf71, 75264, stream=raw_stream0)
            del arg67_1
            del arg75_1
            del buf71
            assert_size_stride(arg77_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_53], Original ATen: [aten.convolution]
            buf81 = extern_kernels.convolution(buf80, arg77_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf81, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf85 = reinterpret_tensor(buf81, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_53, input_54, input_55], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf85, arg78_1, arg79_1, arg80_1, 196, 384, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            assert_size_stride(arg81_1, (1536, 384), (384, 1), 'input')
            buf86 = reinterpret_tensor(buf78, (196, 1536), (1536, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [input_53, input_54, input_55, input_56], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf85, (196, 384), (384, 1), 0), reinterpret_tensor(arg81_1, (384, 1536), (1, 384), 0), out=buf86)
            del arg81_1
            assert_size_stride(arg82_1, (1536, ), (1, ), 'input')
            buf87 = reinterpret_tensor(buf86, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf87, arg82_1, 301056, stream=raw_stream0)
            del arg82_1
            assert_size_stride(arg83_1, (384, 1536), (1536, 1), 'input')
            buf88 = reinterpret_tensor(buf85, (196, 384), (384, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [input_56, input_57, input_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf87, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg83_1, (1536, 384), (1, 1536), 0), out=buf88)
            del arg83_1
            assert_size_stride_grouped((arg76_1, arg84_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf89 = reinterpret_tensor(buf88, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [input_58, input_59, result_14, result_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf89, arg76_1, arg84_1, buf80, 75264, stream=raw_stream0)
            del arg76_1
            del arg84_1
            del buf80
            assert_size_stride(arg86_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_60], Original ATen: [aten.convolution]
            buf90 = extern_kernels.convolution(buf89, arg86_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf90, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf94 = reinterpret_tensor(buf90, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [input_60, input_61, input_62], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf94, arg87_1, arg88_1, arg89_1, 196, 384, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            assert_size_stride(arg90_1, (1536, 384), (384, 1), 'input')
            buf95 = reinterpret_tensor(buf87, (196, 1536), (1536, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [input_60, input_61, input_62, input_63], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf94, (196, 384), (384, 1), 0), reinterpret_tensor(arg90_1, (384, 1536), (1, 384), 0), out=buf95)
            del arg90_1
            assert_size_stride(arg91_1, (1536, ), (1, ), 'input')
            buf96 = reinterpret_tensor(buf95, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [input_63, input_64], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf96, arg91_1, 301056, stream=raw_stream0)
            del arg91_1
            assert_size_stride(arg92_1, (384, 1536), (1536, 1), 'input')
            buf97 = reinterpret_tensor(buf94, (196, 384), (384, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [input_63, input_64, input_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf96, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg92_1, (1536, 384), (1, 1536), 0), out=buf97)
            del arg92_1
            assert_size_stride_grouped((arg85_1, arg93_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf98 = reinterpret_tensor(buf97, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [input_65, input_66, result_16, result_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf98, arg85_1, arg93_1, buf89, 75264, stream=raw_stream0)
            del arg85_1
            del arg93_1
            del buf89
            assert_size_stride(arg95_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_67], Original ATen: [aten.convolution]
            buf99 = extern_kernels.convolution(buf98, arg95_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf99, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg95_1
            assert_size_stride_grouped((arg96_1, arg97_1, arg98_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf103 = reinterpret_tensor(buf99, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [input_67, input_68, input_69], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf103, arg96_1, arg97_1, arg98_1, 196, 384, stream=raw_stream0)
            del arg96_1
            del arg97_1
            del arg98_1
            assert_size_stride(arg99_1, (1536, 384), (384, 1), 'input')
            buf104 = reinterpret_tensor(buf96, (196, 1536), (1536, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [input_67, input_68, input_69, input_70], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf103, (196, 384), (384, 1), 0), reinterpret_tensor(arg99_1, (384, 1536), (1, 384), 0), out=buf104)
            del arg99_1
            assert_size_stride(arg100_1, (1536, ), (1, ), 'input')
            buf105 = reinterpret_tensor(buf104, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf104  # reuse
            # Topologically Sorted Source Nodes: [input_70, input_71], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf105, arg100_1, 301056, stream=raw_stream0)
            del arg100_1
            assert_size_stride(arg101_1, (384, 1536), (1536, 1), 'input')
            buf106 = reinterpret_tensor(buf103, (196, 384), (384, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [input_70, input_71, input_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf105, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg101_1, (1536, 384), (1, 1536), 0), out=buf106)
            del arg101_1
            assert_size_stride_grouped((arg94_1, arg102_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf107 = reinterpret_tensor(buf106, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [input_72, input_73, result_18, result_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf107, arg94_1, arg102_1, buf98, 75264, stream=raw_stream0)
            del arg102_1
            del arg94_1
            del buf98
            assert_size_stride(arg104_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_74], Original ATen: [aten.convolution]
            buf108 = extern_kernels.convolution(buf107, arg104_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf108, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg104_1
            assert_size_stride_grouped((arg105_1, arg106_1, arg107_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf112 = reinterpret_tensor(buf108, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75, input_76], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf112, arg105_1, arg106_1, arg107_1, 196, 384, stream=raw_stream0)
            del arg105_1
            del arg106_1
            del arg107_1
            assert_size_stride(arg108_1, (1536, 384), (384, 1), 'input')
            buf113 = reinterpret_tensor(buf105, (196, 1536), (1536, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [input_74, input_75, input_76, input_77], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf112, (196, 384), (384, 1), 0), reinterpret_tensor(arg108_1, (384, 1536), (1, 384), 0), out=buf113)
            del arg108_1
            assert_size_stride(arg109_1, (1536, ), (1, ), 'input')
            buf114 = reinterpret_tensor(buf113, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [input_77, input_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf114, arg109_1, 301056, stream=raw_stream0)
            del arg109_1
            assert_size_stride(arg110_1, (384, 1536), (1536, 1), 'input')
            buf115 = reinterpret_tensor(buf112, (196, 384), (384, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [input_77, input_78, input_79], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf114, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg110_1, (1536, 384), (1, 1536), 0), out=buf115)
            del arg110_1
            assert_size_stride_grouped((arg103_1, arg111_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf116 = reinterpret_tensor(buf115, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [input_79, input_80, result_20, result_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf116, arg103_1, arg111_1, buf107, 75264, stream=raw_stream0)
            del arg103_1
            del arg111_1
            del buf107
            assert_size_stride(arg113_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_81], Original ATen: [aten.convolution]
            buf117 = extern_kernels.convolution(buf116, arg113_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf117, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            assert_size_stride_grouped((arg114_1, arg115_1, arg116_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf121 = reinterpret_tensor(buf117, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf121, arg114_1, arg115_1, arg116_1, 196, 384, stream=raw_stream0)
            del arg114_1
            del arg115_1
            del arg116_1
            assert_size_stride(arg117_1, (1536, 384), (384, 1), 'input')
            buf122 = reinterpret_tensor(buf114, (196, 1536), (1536, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [input_81, input_82, input_83, input_84], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf121, (196, 384), (384, 1), 0), reinterpret_tensor(arg117_1, (384, 1536), (1, 384), 0), out=buf122)
            del arg117_1
            assert_size_stride(arg118_1, (1536, ), (1, ), 'input')
            buf123 = reinterpret_tensor(buf122, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [input_84, input_85], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf123, arg118_1, 301056, stream=raw_stream0)
            del arg118_1
            assert_size_stride(arg119_1, (384, 1536), (1536, 1), 'input')
            buf124 = reinterpret_tensor(buf121, (196, 384), (384, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [input_84, input_85, input_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf123, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg119_1, (1536, 384), (1, 1536), 0), out=buf124)
            del arg119_1
            assert_size_stride_grouped((arg112_1, arg120_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf125 = reinterpret_tensor(buf124, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [input_86, input_87, result_22, result_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf125, arg112_1, arg120_1, buf116, 75264, stream=raw_stream0)
            del arg112_1
            del arg120_1
            del buf116
            assert_size_stride(arg122_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_88], Original ATen: [aten.convolution]
            buf126 = extern_kernels.convolution(buf125, arg122_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf126, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg122_1
            assert_size_stride_grouped((arg123_1, arg124_1, arg125_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf130 = reinterpret_tensor(buf126, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf126  # reuse
            # Topologically Sorted Source Nodes: [input_88, input_89, input_90], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf130, arg123_1, arg124_1, arg125_1, 196, 384, stream=raw_stream0)
            del arg123_1
            del arg124_1
            del arg125_1
            assert_size_stride(arg126_1, (1536, 384), (384, 1), 'input')
            buf131 = reinterpret_tensor(buf123, (196, 1536), (1536, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [input_88, input_89, input_90, input_91], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf130, (196, 384), (384, 1), 0), reinterpret_tensor(arg126_1, (384, 1536), (1, 384), 0), out=buf131)
            del arg126_1
            assert_size_stride(arg127_1, (1536, ), (1, ), 'input')
            buf132 = reinterpret_tensor(buf131, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf132, arg127_1, 301056, stream=raw_stream0)
            del arg127_1
            assert_size_stride(arg128_1, (384, 1536), (1536, 1), 'input')
            buf133 = reinterpret_tensor(buf130, (196, 384), (384, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [input_91, input_92, input_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf132, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg128_1, (1536, 384), (1, 1536), 0), out=buf133)
            del arg128_1
            assert_size_stride_grouped((arg121_1, arg129_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf134 = reinterpret_tensor(buf133, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf133  # reuse
            # Topologically Sorted Source Nodes: [input_93, input_94, result_24, result_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf134, arg121_1, arg129_1, buf125, 75264, stream=raw_stream0)
            del arg121_1
            del arg129_1
            del buf125
            assert_size_stride(arg131_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_95], Original ATen: [aten.convolution]
            buf135 = extern_kernels.convolution(buf134, arg131_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf135, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg131_1
            assert_size_stride_grouped((arg132_1, arg133_1, arg134_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf139 = reinterpret_tensor(buf135, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [input_95, input_96, input_97], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf139, arg132_1, arg133_1, arg134_1, 196, 384, stream=raw_stream0)
            del arg132_1
            del arg133_1
            del arg134_1
            assert_size_stride(arg135_1, (1536, 384), (384, 1), 'input')
            buf140 = reinterpret_tensor(buf132, (196, 1536), (1536, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [input_95, input_96, input_97, input_98], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf139, (196, 384), (384, 1), 0), reinterpret_tensor(arg135_1, (384, 1536), (1, 384), 0), out=buf140)
            del arg135_1
            assert_size_stride(arg136_1, (1536, ), (1, ), 'input')
            buf141 = reinterpret_tensor(buf140, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [input_98, input_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf141, arg136_1, 301056, stream=raw_stream0)
            del arg136_1
            assert_size_stride(arg137_1, (384, 1536), (1536, 1), 'input')
            buf142 = reinterpret_tensor(buf139, (196, 384), (384, 1), 0); del buf139  # reuse
            # Topologically Sorted Source Nodes: [input_98, input_99, input_100], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf141, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg137_1, (1536, 384), (1, 1536), 0), out=buf142)
            del arg137_1
            assert_size_stride_grouped((arg130_1, arg138_1), ((384, 1, 1), (384, )), ((1, 1, 1), (1, )), 'input')
            buf143 = reinterpret_tensor(buf142, (1, 384, 14, 14), (75264, 1, 5376, 384), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [input_100, input_101, result_26, result_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_16.run(buf143, arg130_1, arg138_1, buf134, 75264, stream=raw_stream0)
            del arg130_1
            del arg138_1
            del buf134
            assert_size_stride(arg140_1, (384, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_102], Original ATen: [aten.convolution]
            buf144 = extern_kernels.convolution(buf143, arg140_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=384, bias=None)
            assert_tensor_metadata(buf144, (1, 384, 14, 14), (75264, 1, 5376, 384), torch.float32, 'torch.ops.aten.convolution.default')
            del arg140_1
            assert_size_stride_grouped((arg141_1, arg142_1, arg143_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf148 = reinterpret_tensor(buf144, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [input_102, input_103, input_104], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_14.run(buf148, arg141_1, arg142_1, arg143_1, 196, 384, stream=raw_stream0)
            del arg141_1
            del arg142_1
            del arg143_1
            assert_size_stride(arg144_1, (1536, 384), (384, 1), 'input')
            buf149 = reinterpret_tensor(buf141, (196, 1536), (1536, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [input_102, input_103, input_104, input_105], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf148, (196, 384), (384, 1), 0), reinterpret_tensor(arg144_1, (384, 1536), (1, 384), 0), out=buf149)
            del arg144_1
            assert_size_stride(arg145_1, (1536, ), (1, ), 'input')
            buf150 = reinterpret_tensor(buf149, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf149  # reuse
            # Topologically Sorted Source Nodes: [input_105, input_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_15.run(buf150, arg145_1, 301056, stream=raw_stream0)
            del arg145_1
            assert_size_stride(arg146_1, (384, 1536), (1536, 1), 'input')
            buf151 = reinterpret_tensor(buf148, (196, 384), (384, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [input_105, input_106, input_107], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf150, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg146_1, (1536, 384), (1, 1536), 0), out=buf151)
            del arg146_1
            del buf150
            assert_size_stride_grouped((arg139_1, arg147_1, arg148_1, arg149_1), ((384, 1, 1), (384, ), (384, ), (384, )), ((1, 1, 1), (1, ), (1, ), (1, )), 'input')
            buf155 = reinterpret_tensor(buf151, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf151  # reuse
            # Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_17.run(buf155, arg139_1, arg147_1, buf143, arg148_1, arg149_1, 196, 384, stream=raw_stream0)
            del arg139_1
            del arg147_1
            del arg148_1
            del arg149_1
            del buf143
            assert_size_stride(arg150_1, (768, 384, 2, 2), (1536, 4, 2, 1), 'input')
            buf156 = empty_strided_cuda((768, 384, 2, 2), (1536, 1, 768, 384), torch.float32)
            # Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10, x_11, input_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_18.run(arg150_1, buf156, 294912, 4, stream=raw_stream0)
            del arg150_1
            # Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10, x_11, input_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            buf157 = extern_kernels.convolution(reinterpret_tensor(buf155, (1, 384, 14, 14), (0, 1, 5376, 384), 0), buf156, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf157, (1, 768, 7, 7), (37632, 1, 5376, 768), torch.float32, 'torch.ops.aten.convolution.default')
            del buf155
            del buf156
            assert_size_stride(arg151_1, (768, ), (1, ), 'input')
            buf158 = buf157; del buf157  # reuse
            # Topologically Sorted Source Nodes: [input_107, input_108, result_28, result_29, x_10, x_11, input_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_19.run(buf158, arg151_1, 37632, stream=raw_stream0)
            del arg151_1
            assert_size_stride(arg153_1, (768, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_110], Original ATen: [aten.convolution]
            buf159 = extern_kernels.convolution(buf158, arg153_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=768, bias=None)
            assert_tensor_metadata(buf159, (1, 768, 7, 7), (37632, 1, 5376, 768), torch.float32, 'torch.ops.aten.convolution.default')
            del arg153_1
            assert_size_stride_grouped((arg154_1, arg155_1, arg156_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf163 = reinterpret_tensor(buf159, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [input_110, input_111, input_112], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_20.run(buf163, arg154_1, arg155_1, arg156_1, 49, 768, stream=raw_stream0)
            del arg154_1
            del arg155_1
            del arg156_1
            assert_size_stride(arg157_1, (3072, 768), (768, 1), 'input')
            buf164 = reinterpret_tensor(buf68, (49, 3072), (3072, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [input_110, input_111, input_112, input_113], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf163, (49, 768), (768, 1), 0), reinterpret_tensor(arg157_1, (768, 3072), (1, 768), 0), out=buf164)
            del arg157_1
            assert_size_stride(arg158_1, (3072, ), (1, ), 'input')
            buf165 = reinterpret_tensor(buf164, (1, 7, 7, 3072), (150528, 21504, 3072, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_113, input_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_21.run(buf165, arg158_1, 150528, stream=raw_stream0)
            del arg158_1
            assert_size_stride(arg159_1, (768, 3072), (3072, 1), 'input')
            buf166 = reinterpret_tensor(buf163, (49, 768), (768, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_113, input_114, input_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf165, (49, 3072), (3072, 1), 0), reinterpret_tensor(arg159_1, (3072, 768), (1, 3072), 0), out=buf166)
            del arg159_1
            assert_size_stride_grouped((arg152_1, arg160_1), ((768, 1, 1), (768, )), ((1, 1, 1), (1, )), 'input')
            buf167 = reinterpret_tensor(buf166, (1, 768, 7, 7), (37632, 1, 5376, 768), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [input_115, input_116, result_30, result_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_22.run(buf167, arg152_1, arg160_1, buf158, 37632, stream=raw_stream0)
            del arg152_1
            del arg160_1
            del buf158
            assert_size_stride(arg162_1, (768, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_117], Original ATen: [aten.convolution]
            buf168 = extern_kernels.convolution(buf167, arg162_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=768, bias=None)
            assert_tensor_metadata(buf168, (1, 768, 7, 7), (37632, 1, 5376, 768), torch.float32, 'torch.ops.aten.convolution.default')
            del arg162_1
            assert_size_stride_grouped((arg163_1, arg164_1, arg165_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf172 = reinterpret_tensor(buf168, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [input_117, input_118, input_119], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_20.run(buf172, arg163_1, arg164_1, arg165_1, 49, 768, stream=raw_stream0)
            del arg163_1
            del arg164_1
            del arg165_1
            assert_size_stride(arg166_1, (3072, 768), (768, 1), 'input')
            buf173 = reinterpret_tensor(buf165, (49, 3072), (3072, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [input_117, input_118, input_119, input_120], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf172, (49, 768), (768, 1), 0), reinterpret_tensor(arg166_1, (768, 3072), (1, 768), 0), out=buf173)
            del arg166_1
            assert_size_stride(arg167_1, (3072, ), (1, ), 'input')
            buf174 = reinterpret_tensor(buf173, (1, 7, 7, 3072), (150528, 21504, 3072, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [input_120, input_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_21.run(buf174, arg167_1, 150528, stream=raw_stream0)
            del arg167_1
            assert_size_stride(arg168_1, (768, 3072), (3072, 1), 'input')
            buf175 = reinterpret_tensor(buf172, (49, 768), (768, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [input_120, input_121, input_122], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf174, (49, 3072), (3072, 1), 0), reinterpret_tensor(arg168_1, (3072, 768), (1, 3072), 0), out=buf175)
            del arg168_1
            assert_size_stride_grouped((arg161_1, arg169_1), ((768, 1, 1), (768, )), ((1, 1, 1), (1, )), 'input')
            buf176 = reinterpret_tensor(buf175, (1, 768, 7, 7), (37632, 1, 5376, 768), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [input_122, input_123, result_32, result_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_22.run(buf176, arg161_1, arg169_1, buf167, 37632, stream=raw_stream0)
            del arg161_1
            del arg169_1
            del buf167
            assert_size_stride(arg171_1, (768, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [input_124], Original ATen: [aten.convolution]
            buf177 = extern_kernels.convolution(buf176, arg171_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=768, bias=None)
            assert_tensor_metadata(buf177, (1, 768, 7, 7), (37632, 1, 5376, 768), torch.float32, 'torch.ops.aten.convolution.default')
            del arg171_1
            assert_size_stride_grouped((arg172_1, arg173_1, arg174_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf181 = reinterpret_tensor(buf177, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf177  # reuse
            # Topologically Sorted Source Nodes: [input_124, input_125, input_126], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_20.run(buf181, arg172_1, arg173_1, arg174_1, 49, 768, stream=raw_stream0)
            del arg172_1
            del arg173_1
            del arg174_1
            assert_size_stride(arg175_1, (3072, 768), (768, 1), 'input')
            buf182 = reinterpret_tensor(buf174, (49, 3072), (3072, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [input_124, input_125, input_126, input_127], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf181, (49, 768), (768, 1), 0), reinterpret_tensor(arg175_1, (768, 3072), (1, 768), 0), out=buf182)
            del arg175_1
            assert_size_stride(arg176_1, (3072, ), (1, ), 'input')
            buf183 = reinterpret_tensor(buf182, (1, 7, 7, 3072), (150528, 21504, 3072, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [input_127, input_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_21.run(buf183, arg176_1, 150528, stream=raw_stream0)
            del arg176_1
            assert_size_stride(arg177_1, (768, 3072), (3072, 1), 'input')
            buf184 = reinterpret_tensor(buf181, (49, 768), (768, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [input_127, input_128, input_129], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf183, (49, 3072), (3072, 1), 0), reinterpret_tensor(arg177_1, (3072, 768), (1, 3072), 0), out=buf184)
            del arg177_1
            del buf183
            assert_size_stride_grouped((arg170_1, arg178_1), ((768, 1, 1), (768, )), ((1, 1, 1), (1, )), 'input')
            buf185 = empty_strided_cuda((1, 768, 1, 1), (768, 1, 768, 768), torch.float32)
            buf186 = reinterpret_tensor(buf185, (1, 768, 1, 1), (768, 1, 1, 1), 0); del buf185  # reuse
            # Topologically Sorted Source Nodes: [input_129, input_130, result_34, result_35, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.permute, aten.mul, aten.add, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_23.run(buf186, arg170_1, arg178_1, buf184, buf176, 768, 49, stream=raw_stream0)
            del arg170_1
            del arg178_1
            del buf176
            del buf184
            assert_size_stride_grouped((arg179_1, arg180_1), ((768, ), (768, )), ((1, ), (1, )), 'input')
            buf190 = reinterpret_tensor(buf186, (1, 1, 1, 768), (768, 1, 768, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_13, x_14], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_as_strided_native_layer_norm_permute_24.run(buf190, arg179_1, arg180_1, 1, 768, stream=raw_stream0)
            del arg179_1
            del arg180_1
            assert_size_stride_grouped((arg182_1, arg181_1), ((1000, ), (1000, 768)), ((1, ), (768, 1)), 'input')
            buf191 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_12, x_13, x_14, x_15, input_131, input_132], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg182_1, reinterpret_tensor(buf190, (1, 768), (0, 1), 0), reinterpret_tensor(arg181_1, (768, 1000), (1, 768), 0), alpha=1, beta=1, out=buf191)
            del arg181_1
            del arg182_1
            del buf190
        return (buf191, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((96, 3, 4, 4), (48, 16, 4, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (3, 1, 672, 3), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((96, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((96, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((384, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((96, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((96, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((96, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((384, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((96, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((96, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((96, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((384, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((96, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((192, 96, 2, 2), (384, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((192, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((192, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((192, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((192, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((192, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((192, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((384, 192, 2, 2), (768, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((384, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((384, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((768, 384, 2, 2), (1536, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((768, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((768, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((768, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((768, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((768, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((768, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((1000, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

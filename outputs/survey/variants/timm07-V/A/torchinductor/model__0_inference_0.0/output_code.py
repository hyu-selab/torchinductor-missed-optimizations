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
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg2_1 : Tensor "f32[1, 3, 256, 256][196608, 65536, 256, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %convolution : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/pm/cpmya5lpgy7j5gt3ohealxt6q5wctwcnczok5agiq3hzpuybqezo.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[24, 3, 4, 4][48, 16, 4, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 9216, 'x': 4608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 72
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


# kernel path: /workspace/work/survey/cache/yj/cyjit34qqf4ahoicxfb74iasst6wmmmmy2m6dsjlzel75p3bh3lw.py
# Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %buf2 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_1 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf4 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=buf4]
#   %arg3_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %convolution : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 64, 64, 24][98304, 64, 1, 4096]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   return %getitem_1,%buf4,%add_1
triton_per_fused_convolution_native_layer_norm_permute_2 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1179936}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4096
    r0_numel = 24
    R0_BLOCK: tl.constexpr = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 24*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 24, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 24.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 24*x0), tmp28, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hn/chnwclb6rvzzic4urzxpfq2tjpj4fr5ha5pxfmyadw3xfttxeq64.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_2 => permute_1
#   x_3 => convolution_1
#   x_4 => permute_2
#   x_5 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %buf7 : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0" = PlaceHolder[target=buf7]
#   %arg6_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %getitem_3 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf9 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=buf9]
#   %arg7_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg7_1]
#   %arg8_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %convolution : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 64, 64, 24][98304, 64, 1, 4096]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_1, %arg5_1, %arg6_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24), kwargs = {})
#   %permute_2 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_1, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_2, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg7_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg8_1), kwargs = {})
#   return %getitem_3,%buf9,%add_3
triton_per_fused_convolution_native_layer_norm_permute_3 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 32},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 393216, 'r0_': 786720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_3(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4096
    r0_numel = 24
    R0_BLOCK: tl.constexpr = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 4096*r0_1), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 24, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 24.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(out_ptr2 + (r0_1 + 24*x0), tmp28, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fo/cfof4hszitf7ocsmfddyg7lfbokh47vwbohcbfkyhaacj36vjouu.py
# Topologically Sorted Source Nodes: [x_6, x_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_6 => add_tensor_25, view_1
#   x_7 => add_4, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %arg10_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %mm_default_23 : Tensor "f32[4096, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_23]
#   %add_tensor_25 : Tensor "f32[4096, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mm_default_23), kwargs = {})
#   %view_1 : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_25, [1, 64, 64, 96]), kwargs = {})
#   %mul_4 : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_1, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_1, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_4 : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 64, 64, 96][393216, 6144, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_4), kwargs = {})
#   return %mul_6
triton_poi_fused__unsafe_view_addmm_gelu_4 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 4718976}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_4(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 393216
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 96)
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


# kernel path: /workspace/work/survey/cache/ch/cchmm3aslcqal4eskbmpa54qhs5qixmygz7h7h4unubz3mfaam6o.py
# Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_9, x_11, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
# Source node to ATen node mapping:
#   input_1 => convolution
#   x => permute
#   x_1 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_11 => mul_7
#   x_12 => permute_5
#   x_13 => add_5
#   x_2 => permute_1
#   x_9 => add_tensor_24, view_3
# Graph fragment:
#   %add_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0" = PlaceHolder[target=add_1]
#   %arg13_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg12_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_default_22 : Tensor "f32[4096, 24][24, 1]cuda:0" = PlaceHolder[target=mm_default_22]
#   %convolution : Tensor "f32[1, 24, 64, 64][98304, 4096, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 64, 64, 24][98304, 64, 1, 4096]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %permute_1 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_1, [0, 3, 1, 2]), kwargs = {})
#   %add_tensor_24 : Tensor "f32[4096, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_22), kwargs = {})
#   %view_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [1, 64, 64, 24]), kwargs = {})
#   %mul_7 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg13_1, %view_3), kwargs = {})
#   %permute_5 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_7, [0, 3, 1, 2]), kwargs = {})
#   %add_5 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_1, %permute_5), kwargs = {})
#   return %add_5
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_5 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1573056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 98304
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 24)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), None)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ti/ctiym242u4j73ozjcwjjth7u6xweci5l6j2mzcmvl6eqf7ifkfug.py
# Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_20 => add_tensor_22, view_7
#   x_22 => mul_13
#   x_23 => permute_9
#   x_24 => add_9
#   x_25 => permute_10
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
# Graph fragment:
#   %add_5 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0" = PlaceHolder[target=add_5]
#   %arg22_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg21_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg21_1]
#   %mm_default_20 : Tensor "f32[4096, 24][24, 1]cuda:0" = PlaceHolder[target=mm_default_20]
#   %getitem_7 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf25 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 4096]cuda:0" = PlaceHolder[target=buf25]
#   %arg23_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %add_tensor_22 : Tensor "f32[4096, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_20), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 64, 64, 24]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg22_1, %view_7), kwargs = {})
#   %permute_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_13, [0, 3, 1, 2]), kwargs = {})
#   %add_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %permute_9), kwargs = {})
#   %permute_10 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   return %getitem_7,%buf25,%add_11
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_6 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1573248}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4096
    r0_numel = 24
    R0_BLOCK: tl.constexpr = 32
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 24*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 24*x0), r0_mask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 24, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 24.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 24*x0), tmp32, r0_mask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gj/cgjwko3ls3v6blonevgiwbxglfekdfttbt32fvest5n2fsx2nnaq.py
# Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_2 => convolution_3
#   x_20 => add_tensor_22, view_7
#   x_22 => mul_13
#   x_23 => permute_9
#   x_24 => add_9
#   x_25 => permute_10
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
#   x_27 => permute_11
# Graph fragment:
#   %arg25_1 : Tensor "f32[48, 24, 2, 2][96, 4, 2, 1]cuda:0" = PlaceHolder[target=arg25_1]
#   %add_tensor_22 : Tensor "f32[4096, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_20), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 64, 64, 24]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg22_1, %view_7), kwargs = {})
#   %permute_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_13, [0, 3, 1, 2]), kwargs = {})
#   %add_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %permute_9), kwargs = {})
#   %permute_10 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   %permute_11 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_11, [0, 3, 1, 2]), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_11, %arg25_1, %arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf28
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 2048, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 36864, 'x': 9216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1152
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 24)
    y1 = yindex // 24
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 24*x2 + 96*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/py/cpy6rppzdpomfs2oj3am4eetbne6tj36hxcjoapzuznnjgf3xlkd.py
# Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_2 => convolution_3
#   x_20 => add_tensor_22, view_7
#   x_22 => mul_13
#   x_23 => permute_9
#   x_24 => add_9
#   x_25 => permute_10
#   x_26 => add_10, add_11, mul_14, mul_15, rsqrt_3, sub_3, var_mean_3
#   x_27 => permute_11
# Graph fragment:
#   %buf29 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=buf29]
#   %arg26_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %add_tensor_22 : Tensor "f32[4096, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg21_1, %mm_default_20), kwargs = {})
#   %view_7 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 64, 64, 24]), kwargs = {})
#   %mul_13 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg22_1, %view_7), kwargs = {})
#   %permute_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_13, [0, 3, 1, 2]), kwargs = {})
#   %add_9 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %permute_9), kwargs = {})
#   %permute_10 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_9, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_10, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_10, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 64, 64, 1][4096, 64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_15 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg23_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 64, 64, 24][98304, 1536, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg24_1), kwargs = {})
#   %permute_11 : Tensor "f32[1, 24, 64, 64][98304, 1, 1536, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_11, [0, 3, 1, 2]), kwargs = {})
#   %convolution_3 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_11, %arg25_1, %arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_3
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_8 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 590016}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_8(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ik/ciktko2zfs42yfzwrhx2copdgqt7gp27vl7yzvm5ltp3rljerdl7.py
# Topologically Sorted Source Nodes: [x_28, x_29, x_30], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_28 => convolution_4
#   x_29 => permute_12
#   x_30 => add_12, add_13, mul_16, mul_17, rsqrt_4, sub_4, var_mean_4
# Graph fragment:
#   %buf31 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=buf31]
#   %arg28_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %getitem_9 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf33 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=buf33]
#   %arg29_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg29_1]
#   %arg30_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %convolution_4 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_3, %arg27_1, %arg28_1, [1, 1], [2, 2], [1, 1], False, [0, 0], 48), kwargs = {})
#   %permute_12 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_4, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_12, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_12, %getitem_9), kwargs = {})
#   %add_12 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_12,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_17 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %arg29_1), kwargs = {})
#   %add_13 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %arg30_1), kwargs = {})
#   return %getitem_9,%buf33,%add_13
triton_per_fused_convolution_native_layer_norm_permute_9 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_9', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 590400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 48, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 48.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 48*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cg/ccgkbmwm4epxjmwihpeut6z6md23usll6maohzbeyhuzid67ukcm.py
# Topologically Sorted Source Nodes: [x_31, x_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_31 => add_tensor_21, view_9
#   x_32 => add_14, erf_2, mul_18, mul_19, mul_20
# Graph fragment:
#   %arg32_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %mm_default_19 : Tensor "f32[1024, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_19]
#   %add_tensor_21 : Tensor "f32[1024, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg32_1, %mm_default_19), kwargs = {})
#   %view_9 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_21, [1, 32, 32, 192]), kwargs = {})
#   %mul_18 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.5), kwargs = {})
#   %mul_19 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_19,), kwargs = {})
#   %add_14 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 32, 32, 192][196608, 6144, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %add_14), kwargs = {})
#   return %mul_20
triton_poi_fused__unsafe_view_addmm_gelu_10 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2360064}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 192)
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


# kernel path: /workspace/work/survey/cache/jh/cjhlz7wcwp3lvzh3wgubgsp2qipirznrlk6cisroqcjb6zzirzyg.py
# Topologically Sorted Source Nodes: [x_34, x_36, x_37, x_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
# Source node to ATen node mapping:
#   x_34 => add_tensor_20, view_11
#   x_36 => mul_21
#   x_37 => permute_15
#   x_38 => add_15
# Graph fragment:
#   %convolution_3 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=convolution_3]
#   %arg35_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg35_1]
#   %arg34_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %mm_default_18 : Tensor "f32[1024, 48][48, 1]cuda:0" = PlaceHolder[target=mm_default_18]
#   %add_tensor_20 : Tensor "f32[1024, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg34_1, %mm_default_18), kwargs = {})
#   %view_11 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_20, [1, 32, 32, 48]), kwargs = {})
#   %mul_21 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg35_1, %view_11), kwargs = {})
#   %permute_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_21, [0, 3, 1, 2]), kwargs = {})
#   %add_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_3, %permute_15), kwargs = {})
#   return %add_15
triton_poi_fused__unsafe_view_add_addmm_mul_permute_11 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_11', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_11(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 49152
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex
    x0 = (xindex % 48)
    tmp0 = tl.load(in_out_ptr0 + (x2), None)
    tmp1 = tl.load(in_ptr0 + (x0), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), None, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), None)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sc/cscu5z4ulvbrtlpd3s6c66qtgrw57eiqlafospgudf4b4uekiszn.py
# Topologically Sorted Source Nodes: [y_embed, getitem_2, add_3, truediv, y_embed_1, getitem_5, arange, dim_t, div, mul_5, truediv_2, dim_t_1, pos_y], Original ATen: [aten.cumsum, aten.slice, aten.add, aten.div, aten.mul, aten.unsqueeze, aten.arange, aten._to_copy, aten.pow]
# Source node to ATen node mapping:
#   add_3 => add_16
#   arange => iota
#   dim_t => convert_element_type_1
#   dim_t_1 => pow_1
#   div => div_2
#   getitem_2 => slice_1
#   getitem_5 => unsqueeze_1
#   mul_5 => mul_24
#   pos_y => div_5
#   truediv => div
#   truediv_2 => div_3
#   y_embed => add_tensor_1, convert_element_type_default_2, convert_element_type_default_3, expand_default_1, iota_default_1, mul_tensor_17, mul_tensor_18, view_default_1
#   y_embed_1 => mul_22
# Graph fragment:
#   %iota_default_1 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %mul_tensor_17 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%iota_default_1, 1), kwargs = {})
#   %add_tensor_1 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_17, 1), kwargs = {})
#   %convert_element_type_default_2 : Tensor "f64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_tensor_1, torch.float64), kwargs = {})
#   %mul_tensor_18 : Tensor "f64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default_2, 1), kwargs = {})
#   %view_default_1 : Tensor "f64[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view.default](args = (%mul_tensor_18, [1, 32, 1]), kwargs = {})
#   %expand_default_1 : Tensor "f64[1, 32, 32][32, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_default_1, [1, 32, 32]), kwargs = {})
#   %convert_element_type_default_3 : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%expand_default_1, torch.float32), kwargs = {})
#   %slice_1 : Tensor "f32[1, 1, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%convert_element_type_default_3, 1, -1, 9223372036854775807), kwargs = {})
#   %add_16 : Tensor "f32[1, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_1, 1e-06), kwargs = {})
#   %div : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_default_3, %add_16), kwargs = {})
#   %mul_22 : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, 6.283185307179586), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_22, 3), kwargs = {})
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %convert_element_type_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota, torch.float32), kwargs = {})
#   %div_2 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor_mode](args = (%convert_element_type_1, 2), kwargs = {rounding_mode: floor})
#   %mul_24 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, 2), kwargs = {})
#   %div_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 32), kwargs = {})
#   %pow_1 : Tensor "f32[32][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Scalar](args = (10000.0, %div_3), kwargs = {})
#   %div_5 : Tensor "f32[1, 32, 32, 32][32768, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze_1, %pow_1), kwargs = {})
#   return %div_5
triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_12 = async_compile.triton('triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_12(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 32)
    x4 = xindex
    tmp0 = (1 + x0).to(tl.float64)
    tmp1 = (tmp0).to(tl.float64)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tl.full([1], 32.000001, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tmp7 = tl.full([1], 6.283185307179586, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = (x1).to(tl.float32)
    tmp10 = (tmp9).to(tl.float32)
    tmp11 = tl.full([1], 2.0, tl.float32)
    tmp12 = triton.language.div_rn(tmp10, tmp11)
    tmp13 = libdevice.floor(tmp12)
    tmp14 = libdevice.isinf(tmp10).to(tl.int1)
    tmp15 = tmp14 == 0
    tmp16 = libdevice.isnan(tmp10).to(tl.int1)
    tmp17 = tmp16 == 0
    tmp18 = tmp15 & tmp17
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tmp11 != tmp19
    tmp21 = tmp14 & tmp20
    tmp22 = tmp10 != tmp19
    tmp23 = tmp18 & tmp22
    tmp24 = libdevice.isinf(tmp11).to(tl.int1)
    tmp25 = tmp10 < tmp19
    tmp26 = tmp11 < tmp19
    tmp27 = tmp25 != tmp26
    tmp28 = tmp24 & tmp27
    tmp29 = tmp23 & tmp28
    tmp30 = tl.full([1], -1.0, tl.float32)
    tmp31 = tl.where(tmp29, tmp30, tmp13)
    tmp32 = tl.full([1], float("nan"), tl.float32)
    tmp33 = tl.where(tmp21, tmp32, tmp31)
    tmp34 = tmp33 * tmp11
    tmp35 = tl.full([1], 0.03125, tl.float32)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.full([1], 10000.0, tl.float32)
    tmp38 = libdevice.pow(tmp37, tmp36)
    tmp39 = (tmp8 / tmp38)
    tl.store(out_ptr0 + (x4), tmp39, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/wd/cwd76q4sef2d7eue6vrpyd5isegi34jtyd6553tffaine4ypurmm.py
# Topologically Sorted Source Nodes: [arange, dim_t, div, mul_5, truediv_2, dim_t_1, x_embed, getitem_3, add_4, truediv_1, x_embed_1, getitem_4, pos_x], Original ATen: [aten.arange, aten._to_copy, aten.div, aten.mul, aten.pow, aten.cumsum, aten.slice, aten.add, aten.unsqueeze]
# Source node to ATen node mapping:
#   add_4 => add_17
#   arange => iota
#   dim_t => convert_element_type_1
#   dim_t_1 => pow_1
#   div => div_2
#   getitem_3 => slice_2
#   getitem_4 => unsqueeze
#   mul_5 => mul_24
#   pos_x => div_4
#   truediv_1 => div_1
#   truediv_2 => div_3
#   x_embed => add_tensor, convert_element_type_default, convert_element_type_default_1, expand_default, iota_default, mul_tensor_15, mul_tensor_16, view_default
#   x_embed_1 => mul_23
# Graph fragment:
#   %iota : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %convert_element_type_1 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%iota, torch.float32), kwargs = {})
#   %div_2 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor_mode](args = (%convert_element_type_1, 2), kwargs = {rounding_mode: floor})
#   %mul_24 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_2, 2), kwargs = {})
#   %div_3 : Tensor "f32[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%mul_24, 32), kwargs = {})
#   %pow_1 : Tensor "f32[32][1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.pow.Scalar](args = (10000.0, %div_3), kwargs = {})
#   %iota_default : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %mul_tensor_15 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%iota_default, 1), kwargs = {})
#   %add_tensor : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_tensor_15, 1), kwargs = {})
#   %convert_element_type_default : Tensor "f64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%add_tensor, torch.float64), kwargs = {})
#   %mul_tensor_16 : Tensor "f64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%convert_element_type_default, 1), kwargs = {})
#   %view_default : Tensor "f64[1, 1, 32][32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.view.default](args = (%mul_tensor_16, [1, 1, 32]), kwargs = {})
#   %expand_default : Tensor "f64[1, 32, 32][32, 0, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%view_default, [1, 32, 32]), kwargs = {})
#   %convert_element_type_default_1 : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%expand_default, torch.float32), kwargs = {})
#   %slice_2 : Tensor "f32[1, 32, 1][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%convert_element_type_default_1, 2, -1, 9223372036854775807), kwargs = {})
#   %add_17 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%slice_2, 1e-06), kwargs = {})
#   %div_1 : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%convert_element_type_default_1, %add_17), kwargs = {})
#   %mul_23 : Tensor "f32[1, 32, 32][1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div_1, 6.283185307179586), kwargs = {})
#   %unsqueeze : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%mul_23, 3), kwargs = {})
#   %div_4 : Tensor "f32[1, 32, 32, 32][32768, 1024, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.div.Tensor](args = (%unsqueeze, %pow_1), kwargs = {})
#   return %div_4
triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_13 = async_compile.triton('triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_13', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_13(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x2 = xindex // 1024
    x1 = ((xindex // 32) % 32)
    x4 = xindex
    tmp0 = (1 + x2).to(tl.float64)
    tmp1 = (tmp0).to(tl.float64)
    tmp2 = tl.full([1], 1.0, tl.float64)
    tmp3 = tmp1 * tmp2
    tmp4 = tmp3.to(tl.float32)
    tmp5 = tl.full([1], 32.000001, tl.float32)
    tmp6 = (tmp4 / tmp5)
    tmp7 = tl.full([1], 6.283185307179586, tl.float32)
    tmp8 = tmp6 * tmp7
    tmp9 = (x1).to(tl.float32)
    tmp10 = (tmp9).to(tl.float32)
    tmp11 = tl.full([1], 2.0, tl.float32)
    tmp12 = triton.language.div_rn(tmp10, tmp11)
    tmp13 = libdevice.floor(tmp12)
    tmp14 = libdevice.isinf(tmp10).to(tl.int1)
    tmp15 = tmp14 == 0
    tmp16 = libdevice.isnan(tmp10).to(tl.int1)
    tmp17 = tmp16 == 0
    tmp18 = tmp15 & tmp17
    tmp19 = tl.full([1], 0.0, tl.float32)
    tmp20 = tmp11 != tmp19
    tmp21 = tmp14 & tmp20
    tmp22 = tmp10 != tmp19
    tmp23 = tmp18 & tmp22
    tmp24 = libdevice.isinf(tmp11).to(tl.int1)
    tmp25 = tmp10 < tmp19
    tmp26 = tmp11 < tmp19
    tmp27 = tmp25 != tmp26
    tmp28 = tmp24 & tmp27
    tmp29 = tmp23 & tmp28
    tmp30 = tl.full([1], -1.0, tl.float32)
    tmp31 = tl.where(tmp29, tmp30, tmp13)
    tmp32 = tl.full([1], float("nan"), tl.float32)
    tmp33 = tl.where(tmp21, tmp32, tmp31)
    tmp34 = tmp33 * tmp11
    tmp35 = tl.full([1], 0.03125, tl.float32)
    tmp36 = tmp34 * tmp35
    tmp37 = tl.full([1], 10000.0, tl.float32)
    tmp38 = libdevice.pow(tmp37, tmp36)
    tmp39 = (tmp8 / tmp38)
    tl.store(out_ptr0 + (x4), tmp39, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nm/cnmxeyjahfp5cwuju43lzatdky6cre3p5lgdcihwac3n2wc76tfn.py
# Topologically Sorted Source Nodes: [getitem_8, sin_1, stack_1, getitem_9, cos_1, pos_y_1, getitem_6, sin, stack, getitem_7, cos, pos_x_1, cat_1], Original ATen: [aten.slice, aten.sin, aten.stack, aten.cos, aten.view, aten.cat]
# Source node to ATen node mapping:
#   cat_1 => cat_3
#   cos => cos
#   cos_1 => cos_1
#   getitem_6 => slice_3
#   getitem_7 => slice_4
#   getitem_8 => slice_5
#   getitem_9 => slice_6
#   pos_x_1 => view_13
#   pos_y_1 => view_14
#   sin => sin
#   sin_1 => sin_1
#   stack => cat_1, unsqueeze_2, unsqueeze_3
#   stack_1 => cat_2, unsqueeze_4, unsqueeze_5
# Graph fragment:
#   %div_5 : Tensor "f32[1, 32, 32, 32][32768, 1, 1024, 32]cuda:0" = PlaceHolder[target=div_5]
#   %div_4 : Tensor "f32[1, 32, 32, 32][32768, 1, 1024, 32]cuda:0" = PlaceHolder[target=div_4]
#   %slice_5 : Tensor "f32[1, 32, 32, 16][32768, 1024, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_5, 3, 0, 9223372036854775807, 2), kwargs = {})
#   %sin_1 : Tensor "f32[1, 32, 32, 16][16384, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%slice_5,), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 32, 32, 16, 1][16384, 512, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin_1, 4), kwargs = {})
#   %slice_6 : Tensor "f32[1, 32, 32, 16][32768, 1024, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_5, 3, 1, 9223372036854775807, 2), kwargs = {})
#   %cos_1 : Tensor "f32[1, 32, 32, 16][16384, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%slice_6,), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 32, 32, 16, 1][16384, 512, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos_1, 4), kwargs = {})
#   %cat_2 : Tensor "f32[1, 32, 32, 16, 2][32768, 1024, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_4, %unsqueeze_5], 4), kwargs = {})
#   %view_14 : Tensor "f32[1, 32, 32, 32][32768, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [1, 32, 32, 32]), kwargs = {})
#   %slice_3 : Tensor "f32[1, 32, 32, 16][32768, 1024, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_4, 3, 0, 9223372036854775807, 2), kwargs = {})
#   %sin : Tensor "f32[1, 32, 32, 16][16384, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%slice_3,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[1, 32, 32, 16, 1][16384, 512, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 4), kwargs = {})
#   %slice_4 : Tensor "f32[1, 32, 32, 16][32768, 1024, 32, 2]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%div_4, 3, 1, 9223372036854775807, 2), kwargs = {})
#   %cos : Tensor "f32[1, 32, 32, 16][16384, 512, 16, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%slice_4,), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[1, 32, 32, 16, 1][16384, 512, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 4), kwargs = {})
#   %cat_1 : Tensor "f32[1, 32, 32, 16, 2][32768, 1024, 32, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_2, %unsqueeze_3], 4), kwargs = {})
#   %view_13 : Tensor "f32[1, 32, 32, 32][32768, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_1, [1, 32, 32, 32]), kwargs = {})
#   %cat_3 : Tensor "f32[1, 32, 32, 64][65536, 2048, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%view_14, %view_13], 3), kwargs = {})
#   return %cat_3
triton_poi_fused_cat_cos_sin_slice_stack_view_14 = async_compile.triton('triton_poi_fused_cat_cos_sin_slice_stack_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_cat_cos_sin_slice_stack_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 786432}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_cat_cos_sin_slice_stack_view_14(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x1 = ((xindex // 32) % 64)
    x0 = (xindex % 32)
    x2 = xindex // 2048
    x3 = xindex
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 32, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = (((x1) % 2)).to(tl.int32)
    tmp8 = tl.full([1], 0, tl.int64)
    tmp9 = tmp7 >= tmp8
    tmp10 = (((x1) % 2)).to(tl.int64)
    tmp11 = (tmp10).to(tl.int64)
    tmp12 = tl.full([1], 1, tl.int64)
    tmp13 = tmp11 < tmp12
    tmp14 = tmp13 & tmp6
    tmp15 = tl.load(in_ptr0 + (x0 + 64*((((x1) // 2) % 16)) + 1024*x2), tmp14, other=0.0)
    tmp16 = tl_math.sin(tmp15)
    tmp17 = tl.full(tmp16.shape, 0.0, tmp16.dtype)
    tmp18 = tl.where(tmp14, tmp16, tmp17)
    tmp19 = tmp7 >= tmp12
    tmp20 = tl.full([1], 2, tl.int64)
    tmp21 = tmp7 < tmp20
    tmp22 = tmp19 & tmp6
    tmp23 = tl.load(in_ptr0 + (32 + x0 + 64*((((x1) // 2) % 16)) + 1024*x2), tmp22, other=0.0)
    tmp24 = tl_math.cos(tmp23)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp22, tmp24, tmp25)
    tmp27 = tl.where(tmp13, tmp18, tmp26)
    tmp28 = tl.full(tmp27.shape, 0.0, tmp27.dtype)
    tmp29 = tl.where(tmp6, tmp27, tmp28)
    tmp30 = tmp0 >= tmp5
    tmp31 = tl.full([1], 64, tl.int64)
    tmp32 = tmp0 < tmp31
    tmp33 = ((((-32) + x1) % 2)).to(tl.int32)
    tmp34 = tl.full([1], 0, tl.int64)
    tmp35 = tmp33 >= tmp34
    tmp36 = ((((-32) + x1) % 2)).to(tl.int64)
    tmp37 = (tmp36).to(tl.int64)
    tmp38 = tl.full([1], 1, tl.int64)
    tmp39 = tmp37 < tmp38
    tmp40 = tmp39 & tmp30
    tmp41 = tl.load(in_ptr1 + (x0 + 64*(((((-32) + x1) // 2) % 16)) + 1024*x2), tmp40, other=0.0)
    tmp42 = tl_math.sin(tmp41)
    tmp43 = tl.full(tmp42.shape, 0.0, tmp42.dtype)
    tmp44 = tl.where(tmp40, tmp42, tmp43)
    tmp45 = tmp33 >= tmp38
    tmp46 = tl.full([1], 2, tl.int64)
    tmp47 = tmp33 < tmp46
    tmp48 = tmp45 & tmp30
    tmp49 = tl.load(in_ptr1 + (32 + x0 + 64*(((((-32) + x1) // 2) % 16)) + 1024*x2), tmp48, other=0.0)
    tmp50 = tl_math.cos(tmp49)
    tmp51 = tl.full(tmp50.shape, 0.0, tmp50.dtype)
    tmp52 = tl.where(tmp48, tmp50, tmp51)
    tmp53 = tl.where(tmp39, tmp44, tmp52)
    tmp54 = tl.full(tmp53.shape, 0.0, tmp53.dtype)
    tmp55 = tl.where(tmp30, tmp53, tmp54)
    tmp56 = tl.where(tmp6, tmp29, tmp55)
    tl.store(out_ptr0 + (x3), tmp56, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gi/cgijvdwp5zkzbo6z335ycuddpxrylopabhr4axv44cjmahevv6zc.py
# Topologically Sorted Source Nodes: [pos, pos_1], Original ATen: [aten.permute, aten.convolution]
# Source node to ATen node mapping:
#   pos => permute_17
#   pos_1 => convolution_6
# Graph fragment:
#   %cat_3 : Tensor "f32[1, 32, 32, 64][65536, 1, 2048, 32]cuda:0" = PlaceHolder[target=cat_3]
#   %permute_17 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%cat_3, [0, 3, 1, 2]), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_17, %arg38_1, %arg39_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf44
triton_poi_fused_convolution_permute_15 = async_compile.triton('triton_poi_fused_convolution_permute_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'z': 64, 'y': 32, 'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'znumel': 'i32', 'ynumel': 'i32', 'xnumel': 'i32', 'ZBLOCK': 'constexpr', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid3D', 'kernel_name': 'triton_poi_fused_convolution_permute_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'z': 524288, 'y': 262144, 'x': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_permute_15(in_ptr0, out_ptr0, znumel, ynumel, xnumel, ZBLOCK : tl.constexpr, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    znumel = 64
    ynumel = 32
    xnumel = 32
    zoffset = tl.program_id(2) * ZBLOCK
    zindex = zoffset + tl.arange(0, ZBLOCK)[:, None, None]
    zmask = zindex < znumel
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[None, :, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y1 = yindex
    z0 = zindex
    tmp0 = tl.load(in_ptr0 + (y1 + 32*z0 + 2048*x2), xmask & ymask & zmask)
    tl.store(out_ptr0 + (z0 + 64*x2 + 2048*y1), tmp0, xmask & ymask & zmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nr/cnr5przdhr56os4uiqjemdcjuk3km4khqzqc2bgrxrfzivh2lail.py
# Topologically Sorted Source Nodes: [x_34, x_36, x_37, x_38, chunk, sp_1, x_39, reshape, x_40, pos, pos_1, reshape_1, pos_encoding, x_41, layer_norm_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat, aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   chunk => split
#   layer_norm_5 => add_19, add_20, mul_25, mul_26, rsqrt_5, sub_5, var_mean_5
#   pos => permute_17
#   pos_1 => convolution_6
#   pos_encoding => permute_18
#   reshape => view_12
#   reshape_1 => view_15
#   sp_1 => convolution_5
#   x_34 => add_tensor_20, view_11
#   x_36 => mul_21
#   x_37 => permute_15
#   x_38 => add_15
#   x_39 => cat
#   x_40 => permute_16
#   x_41 => add_18
# Graph fragment:
#   %buf40 : Tensor "f32[1, 24, 32, 32][24576, 1024, 32, 1]cuda:0" = PlaceHolder[target=buf40]
#   %arg37_1 : Tensor "f32[24][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %add_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=add_15]
#   %buf45 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=buf45]
#   %arg39_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %add_18 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0" = PlaceHolder[target=add_18]
#   %getitem_13 : Tensor "f32[1, 1024, 1][1024, 1, 1024]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf48 : Tensor "f32[1, 1024, 1][1024, 1, 1024]cuda:0" = PlaceHolder[target=buf48]
#   %arg41_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg41_1]
#   %arg42_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %add_tensor_20 : Tensor "f32[1024, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg34_1, %mm_default_18), kwargs = {})
#   %view_11 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_20, [1, 32, 32, 48]), kwargs = {})
#   %mul_21 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg35_1, %view_11), kwargs = {})
#   %permute_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_21, [0, 3, 1, 2]), kwargs = {})
#   %add_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_3, %permute_15), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_15, 24, 1), kwargs = {})
#   %convolution_5 : Tensor "f32[1, 24, 32, 32][24576, 1, 768, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_10, %arg36_1, %arg37_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24), kwargs = {})
#   %cat : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_5, %getitem_11], 1), kwargs = {})
#   %view_12 : Tensor "f32[1, 48, 1024][49152, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat, [1, 48, 1024]), kwargs = {})
#   %permute_16 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1]), kwargs = {})
#   %permute_17 : Tensor "f32[1, 64, 32, 32][65536, 1, 2048, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%cat_3, [0, 3, 1, 2]), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_17, %arg38_1, %arg39_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_15 : Tensor "f32[1, 48, 1024][49152, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_6, [1, 48, 1024]), kwargs = {})
#   %permute_18 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 2, 1]), kwargs = {})
#   %add_18 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_16, %permute_18), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_18, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_18, %getitem_13), kwargs = {})
#   %add_19 : Tensor "f32[1, 1024, 1][1024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 1024, 1][1024, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %mul_25 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_26 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %arg41_1), kwargs = {})
#   %add_20 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_26, %arg42_1), kwargs = {})
#   return %add_18,%getitem_13,%buf48,%add_20
triton_per_fused__unsafe_view_add_addmm_cat_convolution_mul_native_layer_norm_permute_split_view_16 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_convolution_mul_native_layer_norm_permute_split_view_16', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_convolution_mul_native_layer_norm_permute_split_view_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 98304, 'r0_': 983616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_convolution_mul_native_layer_norm_permute_split_view_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp17 = tl.load(in_out_ptr0 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp18 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp43 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp45 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp0 = (r0_1).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (r0_1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 24, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0 + 1024*(r0_1)), r0_mask & tmp6 & xmask, eviction_policy='evict_first', other=0.0)
    tmp8 = tl.load(in_ptr1 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 + tmp8
    tmp10 = tl.full(tmp9.shape, 0.0, tmp9.dtype)
    tmp11 = tl.where(tmp6, tmp9, tmp10)
    tmp12 = tmp0 >= tmp5
    tmp13 = tl.full([1, 1], 48, tl.int64)
    tmp14 = tmp0 < tmp13
    tmp15 = tl.load(in_ptr2 + (24 + 48*x0 + ((-24) + r0_1)), r0_mask & tmp12 & xmask, eviction_policy='evict_last', other=0.0)
    tmp16 = tl.where(tmp6, tmp11, tmp15)
    tmp19 = tmp17 + tmp18
    tmp20 = tmp16 + tmp19
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(r0_mask & xmask, tmp21, 0)
    tmp24 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp26 = tl.where(r0_mask & xmask, tmp24, 0)
    tmp27 = tl.sum(tmp26, 1)[:, None].to(tl.float32)
    tmp28 = (tl.full([1, 1], 48, tl.int32)).to(tl.float32)
    tmp29 = (tmp27 / tmp28)
    tmp30 = tmp21 - tmp29
    tmp31 = tmp30 * tmp30
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(r0_mask & xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = tmp20 - tmp29
    tmp37 = tl.full([1, 1], 48.0, tl.float32)
    tmp38 = (tmp35 / tmp37)
    tmp39 = tl.full([1, 1], 1e-06, tl.float32)
    tmp40 = tmp38 + tmp39
    tmp41 = libdevice.rsqrt(tmp40)
    tmp42 = tmp36 * tmp41
    tmp44 = tmp42 * tmp43
    tmp46 = tmp44 + tmp45
    tl.store(in_out_ptr0 + (r0_1 + 48*x0), tmp20, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 48*x0), tmp46, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tv/ctva6kwlz3ezep77atqvxuwbh6quhwzqvilx3jw4isebmchi7egq.py
# Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_6 => view_17
#   normalize => pow_2, sum_1
#   qkv => permute_20
#   reshape_2 => view_18
#   unbind => unbind
# Graph fragment:
#   %addmm_6 : Tensor "f32[1024, 144][144, 1]cuda:0" = PlaceHolder[target=addmm_6]
#   %view_17 : Tensor "f32[1, 1024, 144][147456, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_6, [1, 1024, 144]), kwargs = {})
#   %view_18 : Tensor "f32[1, 1024, 3, 4, 12][147456, 144, 48, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_17, [1, 1024, 3, 4, -1]), kwargs = {})
#   %permute_20 : Tensor "f32[3, 1, 4, 12, 1024][48, 147456, 12, 1, 144]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_20,), kwargs = {})
#   %pow_2 : Tensor "f32[1, 4, 12, 1024][49152, 12, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_14, 2.0), kwargs = {})
#   %sum_1 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_2, [3], True), kwargs = {})
#   return %buf52
triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_17 = async_compile.triton('triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_17', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 199680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_17(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 48)
    x1 = xindex // 48
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 144*r0_2 + 18432*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tmp0 * tmp0
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp3, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/d3/cd34u2lwvhibgpqi27daukrdjubdk6vm3kfj643qjfzmteqvcnje.py
# Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_6 => view_17
#   normalize => pow_2, sum_1
#   qkv => permute_20
#   reshape_2 => view_18
#   unbind => unbind
# Graph fragment:
#   %buf52 : Tensor "f32[1, 4, 12, 1, 8][384, 12, 1, 384, 48]cuda:0" = PlaceHolder[target=buf52]
#   %view_17 : Tensor "f32[1, 1024, 144][147456, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_6, [1, 1024, 144]), kwargs = {})
#   %view_18 : Tensor "f32[1, 1024, 3, 4, 12][147456, 144, 48, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_17, [1, 1024, 3, 4, -1]), kwargs = {})
#   %permute_20 : Tensor "f32[3, 1, 4, 12, 1024][48, 147456, 12, 1, 144]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_20,), kwargs = {})
#   %pow_2 : Tensor "f32[1, 4, 12, 1024][49152, 12, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_14, 2.0), kwargs = {})
#   %sum_1 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_2, [3], True), kwargs = {})
#   return %sum_1
triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18 = async_compile.triton('triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 8},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1920, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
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
    tmp0 = tl.load(in_ptr0 + (x0 + 48*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/25/c25n4rz7r57hclrq5yfr6apgwy62dg4goagjml3fwxpighgj57pz.py
# Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_6 => view_17
#   normalize_1 => pow_4, sum_2
#   qkv => permute_20
#   reshape_2 => view_18
#   unbind => unbind
# Graph fragment:
#   %addmm_6 : Tensor "f32[1024, 144][144, 1]cuda:0" = PlaceHolder[target=addmm_6]
#   %view_17 : Tensor "f32[1, 1024, 144][147456, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_6, [1, 1024, 144]), kwargs = {})
#   %view_18 : Tensor "f32[1, 1024, 3, 4, 12][147456, 144, 48, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_17, [1, 1024, 3, 4, -1]), kwargs = {})
#   %permute_20 : Tensor "f32[3, 1, 4, 12, 1024][48, 147456, 12, 1, 144]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_20,), kwargs = {})
#   %pow_4 : Tensor "f32[1, 4, 12, 1024][49152, 12, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_15, 2.0), kwargs = {})
#   %sum_2 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_4, [3], True), kwargs = {})
#   return %buf54
triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_19 = async_compile.triton('triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_19', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 199680, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_19(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 384
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 48)
    x1 = xindex // 48
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (48 + x0 + 144*r0_2 + 18432*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tmp0 * tmp0
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp3, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l3/cl3qfwk5yugpc2zob6so2ob4mm7zwikjd6q2yisircg66xi5hxv6.py
# Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_6 => view_17
#   normalize => clamp_min, div_6, expand, pow_3
#   qkv => permute_20
#   reshape_2 => view_18
#   unbind => unbind
# Graph fragment:
#   %addmm_6 : Tensor "f32[1024, 144][144, 1]cuda:0" = PlaceHolder[target=addmm_6]
#   %sum_1 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=sum_1]
#   %view_17 : Tensor "f32[1, 1024, 144][147456, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_6, [1, 1024, 144]), kwargs = {})
#   %view_18 : Tensor "f32[1, 1024, 3, 4, 12][147456, 144, 48, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_17, [1, 1024, 3, 4, -1]), kwargs = {})
#   %permute_20 : Tensor "f32[3, 1, 4, 12, 1024][48, 147456, 12, 1, 144]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_20,), kwargs = {})
#   %pow_3 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_1, 0.5), kwargs = {})
#   %clamp_min : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_3, 1e-12), kwargs = {})
#   %expand : Tensor "f32[1, 4, 12, 1024][48, 12, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min, [1, 4, 12, 1024]), kwargs = {})
#   %div_6 : Tensor "f32[1, 4, 12, 1024][49152, 12, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_14, %expand), kwargs = {})
#   return %expand_2
triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_20 = async_compile.triton('triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 196608, 'x': 393408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_20(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 48
    xnumel = 1024
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 144*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tl.sqrt_rn(tmp1)
    tmp3 = tl.full([1, 1], 1e-12, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = (tmp0 / tmp4)
    tl.store(out_ptr0 + (x1 + 1024*y0), tmp5, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/su/csulzh2kqagqhjfmlmyflkpjgrhjxlkxmebwrpm2lshyauqskh4f.py
# Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_6 => view_17
#   normalize_1 => clamp_min_1, div_7, expand_1, pow_5
#   qkv => permute_20
#   reshape_2 => view_18
#   unbind => unbind
# Graph fragment:
#   %addmm_6 : Tensor "f32[1024, 144][144, 1]cuda:0" = PlaceHolder[target=addmm_6]
#   %sum_2 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=sum_2]
#   %view_17 : Tensor "f32[1, 1024, 144][147456, 144, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_6, [1, 1024, 144]), kwargs = {})
#   %view_18 : Tensor "f32[1, 1024, 3, 4, 12][147456, 144, 48, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_17, [1, 1024, 3, 4, -1]), kwargs = {})
#   %permute_20 : Tensor "f32[3, 1, 4, 12, 1024][48, 147456, 12, 1, 144]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_18, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_20,), kwargs = {})
#   %pow_5 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_2, 0.5), kwargs = {})
#   %clamp_min_1 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_5, 1e-12), kwargs = {})
#   %expand_1 : Tensor "f32[1, 4, 12, 1024][48, 12, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min_1, [1, 4, 12, 1024]), kwargs = {})
#   %div_7 : Tensor "f32[1, 4, 12, 1024][49152, 12, 1, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_15, %expand_1), kwargs = {})
#   return %div_7
triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_21 = async_compile.triton('triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 196608, 'x': 393408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_21(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 48
    xnumel = 1024
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (48 + y0 + 144*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tl.sqrt_rn(tmp1)
    tmp3 = tl.full([1, 1], 1e-12, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = (tmp0 / tmp4)
    tl.store(out_ptr0 + (x1 + 1024*y0), tmp5, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/er/cereywkwysdkurx6bl7xsl7edzpn5rnmoaingzkutnbnbemyqds7.py
# Topologically Sorted Source Nodes: [matmul, attn_1], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
# Source node to ATen node mapping:
#   attn_1 => div_8, exp, sum_3, where_self_5
#   matmul => view_21
# Graph fragment:
#   %bmm : Tensor "f32[4, 12, 12][144, 12, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg45_1 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg45_1]
#   %any_dims_2 : Tensor "b8[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=any_dims_2]
#   %amax_default_4 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=amax_default_4]
#   %amax_default_5 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=amax_default_5]
#   %exp : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0" = PlaceHolder[target=exp]
#   %sum_3 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 48]cuda:0" = PlaceHolder[target=sum_3]
#   %view_21 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [1, 4, 12, 12]), kwargs = {})
#   %mul_tensor_10 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_21, %arg45_1), kwargs = {})
#   %eq_tensor_2 : Tensor "b8[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%mul_tensor_10, %mul_tensor_10), kwargs = {})
#   %abs_default_2 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%mul_tensor_10,), kwargs = {})
#   %ne_scalar_2 : Tensor "b8[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_default_2, inf), kwargs = {})
#   %mul_tensor_14 : Tensor "b8[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_tensor_2, %ne_scalar_2), kwargs = {})
#   %logical_not_default_4 : Tensor "b8[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_tensor_14,), kwargs = {})
#   %any_dims_2 : Tensor "b8[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_default_4, [-1], True), kwargs = {})
#   %logical_not_default_5 : Tensor "b8[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_dims_2,), kwargs = {})
#   %ge_scalar_2 : Tensor "b8[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%arg45_1, 0), kwargs = {})
#   %scalar_tensor_default_2 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (1,), kwargs = {dtype: torch.float32, device: cuda:0, pin_memory: False})
#   %neg_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%scalar_tensor_default_2,), kwargs = {})
#   %where_self_4 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%ge_scalar_2, %scalar_tensor_default_2, %neg_default_2), kwargs = {})
#   %mul_tensor_11 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_21, %where_self_4), kwargs = {})
#   %amax_default_4 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_11, [-1], True), kwargs = {})
#   %sub_tensor_4 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_11, %amax_default_4), kwargs = {})
#   %mul_tensor_12 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_self_4, %arg45_1), kwargs = {})
#   %mul_tensor_13 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_tensor_4, %mul_tensor_12), kwargs = {})
#   %amax_default_5 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_10, [-1], True), kwargs = {})
#   %sub_tensor_5 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_10, %amax_default_5), kwargs = {})
#   %where_self_5 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_not_default_5, %mul_tensor_13, %sub_tensor_5), kwargs = {})
#   %exp : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%where_self_5,), kwargs = {})
#   %sum_3 : Tensor "f32[1, 4, 12, 1][48, 12, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp, [-1], True), kwargs = {})
#   %div_8 : Tensor "f32[1, 4, 12, 12][576, 144, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp, %sum_3), kwargs = {})
#   return %any_dims_2,%amax_default_4,%amax_default_5,%exp,%sum_3,%expand_4
triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_22 = async_compile.triton('triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 16},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_22', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 6912}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_22(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 48
    r0_numel = 12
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
    x3 = xindex
    x1 = xindex // 12
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 12*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1, 1], float("inf"), tl.float32)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, False)
    tmp12 = triton_helpers.any(tmp11, 1)[:, None].to(tl.int1)
    tmp13 = tl.full([1, 1], 0.0, tl.float32)
    tmp14 = tmp1 >= tmp13
    tmp15 = tl.full([1, 1], 1.0, tl.float32)
    tmp16 = tl.full([1, 1], -1.0, tl.float32)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tmp0 * tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(r0_mask & xmask, tmp19, float("-inf"))
    tmp22 = triton_helpers.max2(tmp21, 1)[:, None].to(tl.float32)
    tmp23 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(r0_mask & xmask, tmp23, float("-inf"))
    tmp26 = triton_helpers.max2(tmp25, 1)[:, None].to(tl.float32)
    tmp27 = tmp12 == 0
    tmp28 = tmp18 - tmp22
    tmp29 = tmp17 * tmp1
    tmp30 = tmp28 * tmp29
    tmp31 = tmp2 - tmp26
    tmp32 = tl.where(tmp27, tmp30, tmp31)
    tmp33 = libdevice.exp(tmp32)
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
    tmp36 = tl.where(r0_mask & xmask, tmp34, 0)
    tmp37 = tl.sum(tmp36, 1)[:, None].to(tl.float32)
    tmp38 = (tmp33 / tmp37)
    tl.store(in_out_ptr0 + (r0_2 + 12*x3), tmp38, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dt/cdt5r3tghtfjx3kmfsim5w2wm3ctuczdjck2ytymj4tnqlu5aerf.py
# Topologically Sorted Source Nodes: [x_44, mul_7, x_46, x_47, x_48], Original ATen: [aten._unsafe_view, aten.add, aten.mul, aten.view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   mul_7 => mul_28
#   x_44 => add_21, view_27
#   x_46 => add_22
#   x_47 => view_28
#   x_48 => add_23, add_24, mul_29, mul_30, rsqrt_6, sub_7, var_mean_6
# Graph fragment:
#   %add_18 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0" = PlaceHolder[target=add_18]
#   %arg40_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %mm : Tensor "f32[1024, 48][48, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg47_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %getitem_18 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=getitem_18]
#   %buf68 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=buf68]
#   %arg48_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %arg49_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %view_27 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 1024, 48]), kwargs = {})
#   %add_21 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_27, %arg47_1), kwargs = {})
#   %mul_28 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg40_1, %add_21), kwargs = {})
#   %add_22 : Tensor "f32[1, 1024, 48][49152, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %mul_28), kwargs = {})
#   %view_28 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_22, [1, 32, 32, 48]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_28, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_28, %getitem_18), kwargs = {})
#   %add_23 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_17, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %mul_29 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_6), kwargs = {})
#   %mul_30 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_29, %arg48_1), kwargs = {})
#   %add_24 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_30, %arg49_1), kwargs = {})
#   return %getitem_18,%buf68,%add_24
triton_per_fused__unsafe_view_add_mul_native_layer_norm_view_23 = async_compile.triton('triton_per_fused__unsafe_view_add_mul_native_layer_norm_view_23', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mul_native_layer_norm_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 787200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mul_native_layer_norm_view_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 48, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 48.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 48*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/by/cbyosg3zn3335hfkjxgpmvkzmx7g4kx7yxavt4cjubgybc5crn2q.py
# Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_52 => add_tensor_18, view_32
#   x_54 => mul_34
#   x_55 => permute_26
#   x_56 => add_26
#   x_57 => permute_27
#   x_58 => add_27, add_28, mul_35, mul_36, rsqrt_7, sub_8, var_mean_7
# Graph fragment:
#   %add_15 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0" = PlaceHolder[target=add_15]
#   %arg54_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg54_1]
#   %arg53_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %mm_default_16 : Tensor "f32[1024, 48][48, 1]cuda:0" = PlaceHolder[target=mm_default_16]
#   %getitem_20 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=getitem_20]
#   %buf75 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1024]cuda:0" = PlaceHolder[target=buf75]
#   %arg55_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg55_1]
#   %arg56_1 : Tensor "f32[48][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %add_tensor_18 : Tensor "f32[1024, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg53_1, %mm_default_16), kwargs = {})
#   %view_32 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_18, [1, 32, 32, 48]), kwargs = {})
#   %mul_34 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %view_32), kwargs = {})
#   %permute_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_34, [0, 3, 1, 2]), kwargs = {})
#   %add_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %permute_26), kwargs = {})
#   %permute_27 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_26, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_27, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_27, %getitem_20), kwargs = {})
#   %add_27 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_19, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_27,), kwargs = {})
#   %mul_35 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_7), kwargs = {})
#   %mul_36 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %arg55_1), kwargs = {})
#   %add_28 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %arg56_1), kwargs = {})
#   return %getitem_20,%buf75,%add_28
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_24 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_24', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 787200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1024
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 48*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 48, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 48.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 48*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ri/cri64ivarfyknkn4ihfzubpebtpbjeq4hapdx7asmudhwab2peul.py
# Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58, x_59, input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_3 => convolution_7
#   x_52 => add_tensor_18, view_32
#   x_54 => mul_34
#   x_55 => permute_26
#   x_56 => add_26
#   x_57 => permute_27
#   x_58 => add_27, add_28, mul_35, mul_36, rsqrt_7, sub_8, var_mean_7
#   x_59 => permute_28
# Graph fragment:
#   %arg57_1 : Tensor "f32[88, 48, 2, 2][192, 4, 2, 1]cuda:0" = PlaceHolder[target=arg57_1]
#   %add_tensor_18 : Tensor "f32[1024, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg53_1, %mm_default_16), kwargs = {})
#   %view_32 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_18, [1, 32, 32, 48]), kwargs = {})
#   %mul_34 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %view_32), kwargs = {})
#   %permute_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_34, [0, 3, 1, 2]), kwargs = {})
#   %add_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %permute_26), kwargs = {})
#   %permute_27 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_26, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_27, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_27, %getitem_20), kwargs = {})
#   %add_27 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_19, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_27,), kwargs = {})
#   %mul_35 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_7), kwargs = {})
#   %mul_36 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %arg55_1), kwargs = {})
#   %add_28 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %arg56_1), kwargs = {})
#   %permute_28 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_28, [0, 3, 1, 2]), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_28, %arg57_1, %arg58_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf78
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_25 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8192, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 135168, 'x': 33792}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_25(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4224
    xnumel = 4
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
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 48*x2 + 192*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/za/czau4a5xg3epm5p2cqxqbdtgqh65owpozx5oojarhxta6yquhipt.py
# Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58, x_59, input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_3 => convolution_7
#   x_52 => add_tensor_18, view_32
#   x_54 => mul_34
#   x_55 => permute_26
#   x_56 => add_26
#   x_57 => permute_27
#   x_58 => add_27, add_28, mul_35, mul_36, rsqrt_7, sub_8, var_mean_7
#   x_59 => permute_28
# Graph fragment:
#   %buf79 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=buf79]
#   %arg58_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %add_tensor_18 : Tensor "f32[1024, 48][48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg53_1, %mm_default_16), kwargs = {})
#   %view_32 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_18, [1, 32, 32, 48]), kwargs = {})
#   %mul_34 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg54_1, %view_32), kwargs = {})
#   %permute_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_34, [0, 3, 1, 2]), kwargs = {})
#   %add_26 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %permute_26), kwargs = {})
#   %permute_27 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_26, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_27, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_27, %getitem_20), kwargs = {})
#   %add_27 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_19, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 32, 32, 1][1024, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_27,), kwargs = {})
#   %mul_35 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_7), kwargs = {})
#   %mul_36 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %arg55_1), kwargs = {})
#   %add_28 : Tensor "f32[1, 32, 32, 48][49152, 1536, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_36, %arg56_1), kwargs = {})
#   %permute_28 : Tensor "f32[1, 48, 32, 32][49152, 1, 1536, 48]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_28, [0, 3, 1, 2]), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_28, %arg57_1, %arg58_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_7
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_26 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 270688}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_26(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 22528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 88)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/e7/ce7bnwnzpihitd6h22kznw6u5bxbhtubeh6lvkrcgx5rkjmu7pnh.py
# Topologically Sorted Source Nodes: [x_60, x_61, x_62], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_60 => convolution_8
#   x_61 => permute_29
#   x_62 => add_29, add_30, mul_37, mul_38, rsqrt_8, sub_9, var_mean_8
# Graph fragment:
#   %buf81 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=buf81]
#   %arg60_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg60_1]
#   %getitem_22 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=getitem_22]
#   %buf83 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=buf83]
#   %arg61_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg61_1]
#   %arg62_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %convolution_8 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_7, %arg59_1, %arg60_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88), kwargs = {})
#   %permute_29 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_8, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_29, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_9 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_29, %getitem_22), kwargs = {})
#   %add_29 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_21, 1e-06), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %mul_37 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %rsqrt_8), kwargs = {})
#   %mul_38 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_37, %arg61_1), kwargs = {})
#   %add_30 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_38, %arg62_1), kwargs = {})
#   return %getitem_22,%buf83,%add_30
triton_per_fused_convolution_native_layer_norm_permute_27 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_27', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 271392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 88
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 88, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 88.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 88*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rf/crfmmqzzn5wlz77fmqibjcq5trbhwbj7j3l7uguc6z74j5br5chd.py
# Topologically Sorted Source Nodes: [x_63, x_64], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_63 => add_tensor_17, view_34
#   x_64 => add_31, erf_4, mul_39, mul_40, mul_41
# Graph fragment:
#   %arg64_1 : Tensor "f32[352][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %mm_default_15 : Tensor "f32[256, 352][352, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %add_tensor_17 : Tensor "f32[256, 352][352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg64_1, %mm_default_15), kwargs = {})
#   %view_34 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_17, [1, 16, 16, 352]), kwargs = {})
#   %mul_39 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_34, 0.5), kwargs = {})
#   %mul_40 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_34, 0.7071067811865476), kwargs = {})
#   %erf_4 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_40,), kwargs = {})
#   %add_31 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_4, 1), kwargs = {})
#   %mul_41 : Tensor "f32[1, 16, 16, 352][90112, 5632, 352, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_39, %add_31), kwargs = {})
#   return %mul_41
triton_poi_fused__unsafe_view_addmm_gelu_28 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_28', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_28', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1082752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_28(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 90112
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 352)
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


# kernel path: /workspace/work/survey/cache/lu/clu2bjsfs5rk7pgu4qnsqwhrh5angtuihsqhwdznxfzkzowtggkc.py
# Topologically Sorted Source Nodes: [x_66, x_68, x_69, x_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
# Source node to ATen node mapping:
#   x_66 => add_tensor_16, view_36
#   x_68 => mul_42
#   x_69 => permute_32
#   x_70 => add_32
# Graph fragment:
#   %convolution_7 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=convolution_7]
#   %arg67_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg67_1]
#   %arg66_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg66_1]
#   %mm_default_14 : Tensor "f32[256, 88][88, 1]cuda:0" = PlaceHolder[target=mm_default_14]
#   %add_tensor_16 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg66_1, %mm_default_14), kwargs = {})
#   %view_36 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_16, [1, 16, 16, 88]), kwargs = {})
#   %mul_42 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg67_1, %view_36), kwargs = {})
#   %permute_32 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_42, [0, 3, 1, 2]), kwargs = {})
#   %add_32 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_7, %permute_32), kwargs = {})
#   return %add_32
triton_poi_fused__unsafe_view_add_addmm_mul_permute_29 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_29', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 361152}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 22528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 88)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), xmask)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nx/cnxx6enfrb7b2mxrs2bpe6y4d45pvdo5t7rvkkgb6c7ffdiidthv.py
# Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_1 => split_1
#   sp_3 => convolution_13
#   sp_4 => add_49
#   x_110 => add_tensor_8, view_52
#   x_112 => mul_66
#   x_113 => permute_48
#   x_114 => add_48
# Graph fragment:
#   %buf126 : Tensor "f32[1, 30, 16, 16][7680, 256, 16, 1]cuda:0" = PlaceHolder[target=buf126]
#   %arg105_1 : Tensor "f32[30][1]cuda:0" = PlaceHolder[target=arg105_1]
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=add_48]
#   %add_tensor_8 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg102_1, %mm_default_6), kwargs = {})
#   %view_52 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [1, 16, 16, 88]), kwargs = {})
#   %mul_66 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg103_1, %view_52), kwargs = {})
#   %permute_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_66, [0, 3, 1, 2]), kwargs = {})
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %permute_48), kwargs = {})
#   %split_1 : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_48, 30, 1), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_31, %arg104_1, %arg105_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30), kwargs = {})
#   %add_49 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_13, %getitem_32), kwargs = {})
#   return %add_49,%convolution_13
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_30 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 32, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_30', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 153600, 'x': 30840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_30(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 30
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
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (30 + y0 + 88*x1), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tl.store(out_ptr0 + (y0 + 30*x1), tmp4, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 88*x1), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rm/crmbesnlwppx7nkypfvuqqq4qt7w4p3ad25cjo2hoddvhyaofxe2.py
# Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4, sp_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_1 => split_1
#   sp_3 => convolution_13
#   sp_4 => add_49
#   sp_5 => convolution_14
#   x_110 => add_tensor_8, view_52
#   x_112 => mul_66
#   x_113 => permute_48
#   x_114 => add_48
# Graph fragment:
#   %buf128 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0" = PlaceHolder[target=buf128]
#   %arg107_1 : Tensor "f32[30][1]cuda:0" = PlaceHolder[target=arg107_1]
#   %add_tensor_8 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg102_1, %mm_default_6), kwargs = {})
#   %view_52 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [1, 16, 16, 88]), kwargs = {})
#   %mul_66 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg103_1, %view_52), kwargs = {})
#   %permute_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_66, [0, 3, 1, 2]), kwargs = {})
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %permute_48), kwargs = {})
#   %split_1 : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_48, 30, 1), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_31, %arg104_1, %arg105_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30), kwargs = {})
#   %add_49 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_13, %getitem_32), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_49, %arg106_1, %arg107_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30), kwargs = {})
#   return %convolution_14
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_31 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_31', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 92280}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_31(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7680
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 30)
    x1 = xindex // 30
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0 + 88*x1), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dy/cdyjasis6ehaxvz2m6kt4hil2gbsudowij2fd7hcrefg6eossaen.py
# Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4, sp_5, x_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat]
# Source node to ATen node mapping:
#   chunk_1 => split_1
#   sp_3 => convolution_13
#   sp_4 => add_49
#   sp_5 => convolution_14
#   x_110 => add_tensor_8, view_52
#   x_112 => mul_66
#   x_113 => permute_48
#   x_114 => add_48
#   x_115 => cat_4
# Graph fragment:
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=add_48]
#   %add_tensor_8 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg102_1, %mm_default_6), kwargs = {})
#   %view_52 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [1, 16, 16, 88]), kwargs = {})
#   %mul_66 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg103_1, %view_52), kwargs = {})
#   %permute_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_66, [0, 3, 1, 2]), kwargs = {})
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_44, %permute_48), kwargs = {})
#   %split_1 : [num_users=3] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_48, 30, 1), kwargs = {})
#   %convolution_13 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_31, %arg104_1, %arg105_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30), kwargs = {})
#   %add_49 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_13, %getitem_32), kwargs = {})
#   %convolution_14 : Tensor "f32[1, 30, 16, 16][7680, 1, 480, 30]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_49, %arg106_1, %arg107_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30), kwargs = {})
#   %cat_4 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_13, %convolution_14, %getitem_33], 1), kwargs = {})
#   return %buf131
triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_32 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_32', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 8192}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 86016}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_32(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 7168
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 28)
    x1 = xindex // 28
    tmp0 = tl.load(in_ptr0 + (60 + x0 + 88*x1), xmask)
    tl.store(out_ptr0 + (x0 + 88*x1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ke/ckeudeman6hnyehrznw3ruqyrbe5ehrzfqybybd5loqjht6leh4t.py
# Topologically Sorted Source Nodes: [reshape_5, x_116, layer_norm_13], Original ATen: [aten.view, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_13 => add_50, add_51, mul_67, mul_68, rsqrt_13, sub_14, var_mean_13
#   reshape_5 => view_53
#   x_116 => permute_49
# Graph fragment:
#   %cat_4 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=cat_4]
#   %getitem_35 : Tensor "f32[1, 256, 1][256, 1, 256]cuda:0" = PlaceHolder[target=getitem_35]
#   %buf134 : Tensor "f32[1, 256, 1][256, 1, 256]cuda:0" = PlaceHolder[target=buf134]
#   %arg109_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %arg110_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %view_53 : Tensor "f32[1, 88, 256][22528, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 88, 256]), kwargs = {})
#   %permute_49 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_53, [0, 2, 1]), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_49, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_14 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_49, %getitem_35), kwargs = {})
#   %add_50 : Tensor "f32[1, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_34, 1e-06), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 256, 1][256, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_50,), kwargs = {})
#   %mul_67 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_14, %rsqrt_13), kwargs = {})
#   %mul_68 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_67, %arg109_1), kwargs = {})
#   %add_51 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_68, %arg110_1), kwargs = {})
#   return %getitem_35,%buf134,%add_51
triton_per_fused_native_layer_norm_permute_view_33 = async_compile.triton('triton_per_fused_native_layer_norm_permute_view_33', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_permute_view_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 271040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_permute_view_33(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 88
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 88, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 88.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-06, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 88*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/rc/crcgeszl7jrnb5u3axctzrwh7wr3h3uhoa5ykdjvmp6ktunkmo5b.py
# Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_20 => view_55
#   normalize_2 => pow_6, sum_4
#   qkv_1 => permute_51
#   reshape_6 => view_56
#   unbind_1 => unbind_1
# Graph fragment:
#   %addmm_19 : Tensor "f32[256, 264][264, 1]cuda:0" = PlaceHolder[target=addmm_19]
#   %view_55 : Tensor "f32[1, 256, 264][67584, 264, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [1, 256, 264]), kwargs = {})
#   %view_56 : Tensor "f32[1, 256, 3, 4, 22][67584, 264, 88, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [1, 256, 3, 4, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[3, 1, 4, 22, 256][88, 67584, 22, 1, 264]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_51,), kwargs = {})
#   %pow_6 : Tensor "f32[1, 4, 22, 256][22528, 22, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_36, 2.0), kwargs = {})
#   %sum_4 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_6, [3], True), kwargs = {})
#   return %buf138
triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_34 = async_compile.triton('triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_34', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 91520, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_34(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 176
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 88)
    x1 = xindex // 88
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x0 + 264*r0_2 + 33792*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tmp0 * tmp0
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp3, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sm/csmy3kmxgrxykhvrdft5zqqdxznarwcil5zignlrh7a5qgrxp4nr.py
# Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_20 => view_55
#   normalize_2 => pow_6, sum_4
#   qkv_1 => permute_51
#   reshape_6 => view_56
#   unbind_1 => unbind_1
# Graph fragment:
#   %buf138 : Tensor "f32[1, 4, 22, 1, 2][176, 22, 1, 176, 88]cuda:0" = PlaceHolder[target=buf138]
#   %view_55 : Tensor "f32[1, 256, 264][67584, 264, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [1, 256, 264]), kwargs = {})
#   %view_56 : Tensor "f32[1, 256, 3, 4, 22][67584, 264, 88, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [1, 256, 3, 4, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[3, 1, 4, 22, 256][88, 67584, 22, 1, 264]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_51,), kwargs = {})
#   %pow_6 : Tensor "f32[1, 4, 22, 256][22528, 22, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_36, 2.0), kwargs = {})
#   %sum_4 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_6, [3], True), kwargs = {})
#   return %sum_4
triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35 = async_compile.triton('triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 1408, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 88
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
    tmp0 = tl.load(in_ptr0 + (x0 + 88*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.sum(tmp3, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vr/cvrfnclld3fe3hdkg4tfdcpqqi3xsp2j6od7ao4kligqnpk2awu5.py
# Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
# Source node to ATen node mapping:
#   linear_20 => view_55
#   normalize_3 => pow_8, sum_5
#   qkv_1 => permute_51
#   reshape_6 => view_56
#   unbind_1 => unbind_1
# Graph fragment:
#   %addmm_19 : Tensor "f32[256, 264][264, 1]cuda:0" = PlaceHolder[target=addmm_19]
#   %view_55 : Tensor "f32[1, 256, 264][67584, 264, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [1, 256, 264]), kwargs = {})
#   %view_56 : Tensor "f32[1, 256, 3, 4, 22][67584, 264, 88, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [1, 256, 3, 4, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[3, 1, 4, 22, 256][88, 67584, 22, 1, 264]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_51,), kwargs = {})
#   %pow_8 : Tensor "f32[1, 4, 22, 256][22528, 22, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_37, 2.0), kwargs = {})
#   %sum_5 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_8, [3], True), kwargs = {})
#   return %buf140
triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_36 = async_compile.triton('triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_36', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 91520, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_36(in_ptr0, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 176
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 88)
    x1 = xindex // 88
    _tmp3 = tl.full([XBLOCK, R0_BLOCK], 0, tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (88 + x0 + 264*r0_2 + 33792*x1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tmp0 * tmp0
        tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
        tmp4 = _tmp3 + tmp2
        _tmp3 = tl.where(r0_mask & xmask, tmp4, _tmp3)
    tmp3 = tl.sum(_tmp3, 1)[:, None]
    tl.store(out_ptr0 + (x3), tmp3, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/v6/cv663j5qr4hsr3wqipqxmj4pvzrcifnsc4te4ds2knl7k4x3sd6y.py
# Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_20 => view_55
#   normalize_2 => clamp_min_2, div_9, expand_6, pow_7
#   qkv_1 => permute_51
#   reshape_6 => view_56
#   unbind_1 => unbind_1
# Graph fragment:
#   %addmm_19 : Tensor "f32[256, 264][264, 1]cuda:0" = PlaceHolder[target=addmm_19]
#   %sum_4 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=sum_4]
#   %view_55 : Tensor "f32[1, 256, 264][67584, 264, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [1, 256, 264]), kwargs = {})
#   %view_56 : Tensor "f32[1, 256, 3, 4, 22][67584, 264, 88, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [1, 256, 3, 4, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[3, 1, 4, 22, 256][88, 67584, 22, 1, 264]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_51,), kwargs = {})
#   %pow_7 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_4, 0.5), kwargs = {})
#   %clamp_min_2 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_7, 1e-12), kwargs = {})
#   %expand_6 : Tensor "f32[1, 4, 22, 256][88, 22, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min_2, [1, 4, 22, 256]), kwargs = {})
#   %div_9 : Tensor "f32[1, 4, 22, 256][22528, 22, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_36, %expand_6), kwargs = {})
#   return %expand_8
triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_37 = async_compile.triton('triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_37', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90112, 'x': 180576}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_37(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 88
    xnumel = 256
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (y0 + 264*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tl.sqrt_rn(tmp1)
    tmp3 = tl.full([1, 1], 1e-12, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = (tmp0 / tmp4)
    tl.store(out_ptr0 + (x1 + 256*y0), tmp5, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zt/cztwkc3agqunhmdpftelj5toecjiqpelwtid6x3irftdhulwzsod.py
# Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_20 => view_55
#   normalize_3 => clamp_min_3, div_10, expand_7, pow_9
#   qkv_1 => permute_51
#   reshape_6 => view_56
#   unbind_1 => unbind_1
# Graph fragment:
#   %addmm_19 : Tensor "f32[256, 264][264, 1]cuda:0" = PlaceHolder[target=addmm_19]
#   %sum_5 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=sum_5]
#   %view_55 : Tensor "f32[1, 256, 264][67584, 264, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_19, [1, 256, 264]), kwargs = {})
#   %view_56 : Tensor "f32[1, 256, 3, 4, 22][67584, 264, 88, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_55, [1, 256, 3, 4, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[3, 1, 4, 22, 256][88, 67584, 22, 1, 264]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_56, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_1 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_51,), kwargs = {})
#   %pow_9 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_5, 0.5), kwargs = {})
#   %clamp_min_3 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_9, 1e-12), kwargs = {})
#   %expand_7 : Tensor "f32[1, 4, 22, 256][88, 22, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min_3, [1, 4, 22, 256]), kwargs = {})
#   %div_10 : Tensor "f32[1, 4, 22, 256][22528, 22, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_37, %expand_7), kwargs = {})
#   return %div_10
triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_38 = async_compile.triton('triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_38', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_38', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 90112, 'x': 180576}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_38(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 88
    xnumel = 256
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (88 + y0 + 264*x1), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tl.sqrt_rn(tmp1)
    tmp3 = tl.full([1, 1], 1e-12, tl.float32)
    tmp4 = tl.maximum(tmp2, tmp3, tl.PropagateNan.ALL)
    tmp5 = (tmp0 / tmp4)
    tl.store(out_ptr0 + (x1 + 256*y0), tmp5, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ic/cic627qptpob5ljvarevdioz44w5yv5jnwiwphlzgam7euckcud6.py
# Topologically Sorted Source Nodes: [matmul_2, attn_4], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
# Source node to ATen node mapping:
#   attn_4 => div_11, exp_1, sum_6, where_self_3
#   matmul_2 => view_59
# Graph fragment:
#   %bmm_2 : Tensor "f32[4, 22, 22][484, 22, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg113_1 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg113_1]
#   %any_dims_1 : Tensor "b8[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=any_dims_1]
#   %amax_default_2 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=amax_default_2]
#   %amax_default_3 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=amax_default_3]
#   %exp_1 : Tensor "f32[1, 4, 22, 22][1952, 484, 22, 1]cuda:0" = PlaceHolder[target=exp_1]
#   %sum_6 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 88]cuda:0" = PlaceHolder[target=sum_6]
#   %view_59 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [1, 4, 22, 22]), kwargs = {})
#   %mul_tensor_5 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_59, %arg113_1), kwargs = {})
#   %eq_tensor_1 : Tensor "b8[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%mul_tensor_5, %mul_tensor_5), kwargs = {})
#   %abs_default_1 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%mul_tensor_5,), kwargs = {})
#   %ne_scalar_1 : Tensor "b8[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_default_1, inf), kwargs = {})
#   %mul_tensor_9 : Tensor "b8[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_tensor_1, %ne_scalar_1), kwargs = {})
#   %logical_not_default_2 : Tensor "b8[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_tensor_9,), kwargs = {})
#   %any_dims_1 : Tensor "b8[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_default_2, [-1], True), kwargs = {})
#   %logical_not_default_3 : Tensor "b8[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_dims_1,), kwargs = {})
#   %ge_scalar_1 : Tensor "b8[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%arg113_1, 0), kwargs = {})
#   %scalar_tensor_default_1 : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (1,), kwargs = {dtype: torch.float32, device: cuda:0, pin_memory: False})
#   %neg_default_1 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%scalar_tensor_default_1,), kwargs = {})
#   %where_self_2 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%ge_scalar_1, %scalar_tensor_default_1, %neg_default_1), kwargs = {})
#   %mul_tensor_6 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_59, %where_self_2), kwargs = {})
#   %amax_default_2 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_6, [-1], True), kwargs = {})
#   %sub_tensor_2 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_6, %amax_default_2), kwargs = {})
#   %mul_tensor_7 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_self_2, %arg113_1), kwargs = {})
#   %mul_tensor_8 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_tensor_2, %mul_tensor_7), kwargs = {})
#   %amax_default_3 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_5, [-1], True), kwargs = {})
#   %sub_tensor_3 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_5, %amax_default_3), kwargs = {})
#   %where_self_3 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_not_default_3, %mul_tensor_8, %sub_tensor_3), kwargs = {})
#   %exp_1 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%where_self_3,), kwargs = {})
#   %sum_6 : Tensor "f32[1, 4, 22, 1][88, 22, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_1, [-1], True), kwargs = {})
#   %div_11 : Tensor "f32[1, 4, 22, 22][1936, 484, 22, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_1, %sum_6), kwargs = {})
#   return %any_dims_1,%amax_default_2,%amax_default_3,%exp_1,%sum_6,%expand_10
triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_39 = async_compile.triton('triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_39', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 23232}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_39(in_out_ptr0, in_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 88
    r0_numel = 22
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
    x3 = xindex
    x1 = xindex // 22
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 22*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1, 1], float("inf"), tl.float32)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, False)
    tmp12 = triton_helpers.any(tmp11, 1)[:, None].to(tl.int1)
    tmp13 = tl.full([1, 1], 0.0, tl.float32)
    tmp14 = tmp1 >= tmp13
    tmp15 = tl.full([1, 1], 1.0, tl.float32)
    tmp16 = tl.full([1, 1], -1.0, tl.float32)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tmp0 * tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(r0_mask & xmask, tmp19, float("-inf"))
    tmp22 = triton_helpers.max2(tmp21, 1)[:, None].to(tl.float32)
    tmp23 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(r0_mask & xmask, tmp23, float("-inf"))
    tmp26 = triton_helpers.max2(tmp25, 1)[:, None].to(tl.float32)
    tmp27 = tmp12 == 0
    tmp28 = tmp18 - tmp22
    tmp29 = tmp17 * tmp1
    tmp30 = tmp28 * tmp29
    tmp31 = tmp2 - tmp26
    tmp32 = tl.where(tmp27, tmp30, tmp31)
    tmp33 = libdevice.exp(tmp32)
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
    tmp36 = tl.where(r0_mask & xmask, tmp34, 0)
    tmp37 = tl.sum(tmp36, 1)[:, None].to(tl.float32)
    tmp38 = (tmp33 / tmp37)
    tl.store(in_out_ptr0 + (r0_2 + 22*x3), tmp38, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dc/cdcrvifgqwbfroabwafuu3kagnorgglmvn6fqqf5cllfydgx4fua.py
# Topologically Sorted Source Nodes: [reshape_5, x_116, x_119, mul_15, x_121, x_122, x_123], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm]
# Source node to ATen node mapping:
#   mul_15 => mul_70
#   reshape_5 => view_53
#   x_116 => permute_49
#   x_119 => add_52, view_65
#   x_121 => add_53
#   x_122 => view_66
#   x_123 => add_54, add_55, mul_71, mul_72, rsqrt_14, sub_16, var_mean_14
# Graph fragment:
#   %cat_4 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=cat_4]
#   %arg108_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %mm_1 : Tensor "f32[256, 88][88, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %arg115_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %getitem_40 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=getitem_40]
#   %buf154 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=buf154]
#   %arg116_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %arg117_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %view_53 : Tensor "f32[1, 88, 256][22528, 1, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_4, [1, 88, 256]), kwargs = {})
#   %permute_49 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_53, [0, 2, 1]), kwargs = {})
#   %view_65 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 256, 88]), kwargs = {})
#   %add_52 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_65, %arg115_1), kwargs = {})
#   %mul_70 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg108_1, %add_52), kwargs = {})
#   %add_53 : Tensor "f32[1, 256, 88][22528, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_49, %mul_70), kwargs = {})
#   %view_66 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_53, [1, 16, 16, 88]), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_66, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_66, %getitem_40), kwargs = {})
#   %add_54 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_39, 1e-06), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_54,), kwargs = {})
#   %mul_71 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_14), kwargs = {})
#   %mul_72 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_71, %arg116_1), kwargs = {})
#   %add_55 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_72, %arg117_1), kwargs = {})
#   return %getitem_40,%buf154,%add_55
triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_40 = async_compile.triton('triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_40', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_40', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 361856}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_40(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 88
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 88, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 88.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 88*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ec/cecvalf2svyumn2iey6ihgburiyzorkiokqlprqapj7ulpanvbrf.py
# Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_127 => add_tensor_6, view_70
#   x_129 => mul_76
#   x_130 => permute_57
#   x_131 => add_57
#   x_132 => permute_58
#   x_133 => add_58, add_59, mul_77, mul_78, rsqrt_15, sub_17, var_mean_15
# Graph fragment:
#   %add_48 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0" = PlaceHolder[target=add_48]
#   %arg122_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %arg121_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %mm_default_4 : Tensor "f32[256, 88][88, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %getitem_42 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=getitem_42]
#   %buf161 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 256]cuda:0" = PlaceHolder[target=buf161]
#   %arg123_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg123_1]
#   %arg124_1 : Tensor "f32[88][1]cuda:0" = PlaceHolder[target=arg124_1]
#   %add_tensor_6 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg121_1, %mm_default_4), kwargs = {})
#   %view_70 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 16, 16, 88]), kwargs = {})
#   %mul_76 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg122_1, %view_70), kwargs = {})
#   %permute_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_76, [0, 3, 1, 2]), kwargs = {})
#   %add_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %permute_57), kwargs = {})
#   %permute_58 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_57, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_58, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_58, %getitem_42), kwargs = {})
#   %add_58 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_41, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_58,), kwargs = {})
#   %mul_77 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_15), kwargs = {})
#   %mul_78 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %arg123_1), kwargs = {})
#   %add_59 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %arg124_1), kwargs = {})
#   return %getitem_42,%buf161,%add_59
triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_41 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_41', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 361856}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_41(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 88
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 88*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 88, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 88.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 88*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/56/c56awkkbbygvvdby7nhwfsbqnkz6gypvwkqc6sh2e4lwsxrmiqe4.py
# Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133, x_134, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_4 => convolution_15
#   x_127 => add_tensor_6, view_70
#   x_129 => mul_76
#   x_130 => permute_57
#   x_131 => add_57
#   x_132 => permute_58
#   x_133 => add_58, add_59, mul_77, mul_78, rsqrt_15, sub_17, var_mean_15
#   x_134 => permute_59
# Graph fragment:
#   %arg125_1 : Tensor "f32[168, 88, 2, 2][352, 4, 2, 1]cuda:0" = PlaceHolder[target=arg125_1]
#   %add_tensor_6 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg121_1, %mm_default_4), kwargs = {})
#   %view_70 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 16, 16, 88]), kwargs = {})
#   %mul_76 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg122_1, %view_70), kwargs = {})
#   %permute_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_76, [0, 3, 1, 2]), kwargs = {})
#   %add_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %permute_57), kwargs = {})
#   %permute_58 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_57, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_58, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_58, %getitem_42), kwargs = {})
#   %add_58 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_41, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_58,), kwargs = {})
#   %mul_77 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_15), kwargs = {})
#   %mul_78 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %arg123_1), kwargs = {})
#   %add_59 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %arg124_1), kwargs = {})
#   %permute_59 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_59, [0, 3, 1, 2]), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_59, %arg125_1, %arg126_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf164
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_42 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 16384, 'x': 4}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_42', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 473088, 'x': 118272}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_42(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 14784
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 88)
    y1 = yindex // 88
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 88*x2 + 352*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/f6/cf6ikk2imnqsdeoc6mdgynznzm7l33b4ivkw5sogrl3amvhtrcw3.py
# Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133, x_134, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
# Source node to ATen node mapping:
#   input_4 => convolution_15
#   x_127 => add_tensor_6, view_70
#   x_129 => mul_76
#   x_130 => permute_57
#   x_131 => add_57
#   x_132 => permute_58
#   x_133 => add_58, add_59, mul_77, mul_78, rsqrt_15, sub_17, var_mean_15
#   x_134 => permute_59
# Graph fragment:
#   %buf165 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=buf165]
#   %arg126_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %add_tensor_6 : Tensor "f32[256, 88][88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg121_1, %mm_default_4), kwargs = {})
#   %view_70 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 16, 16, 88]), kwargs = {})
#   %mul_76 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg122_1, %view_70), kwargs = {})
#   %permute_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_76, [0, 3, 1, 2]), kwargs = {})
#   %add_57 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_48, %permute_57), kwargs = {})
#   %permute_58 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%add_57, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_58, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_58, %getitem_42), kwargs = {})
#   %add_58 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_41, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 16, 16, 1][256, 16, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_58,), kwargs = {})
#   %mul_77 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_15), kwargs = {})
#   %mul_78 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_77, %arg123_1), kwargs = {})
#   %add_59 : Tensor "f32[1, 16, 16, 88][22528, 1408, 88, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_78, %arg124_1), kwargs = {})
#   %permute_59 : Tensor "f32[1, 88, 16, 16][22528, 1, 1408, 88]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_59, [0, 3, 1, 2]), kwargs = {})
#   %convolution_15 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%permute_59, %arg125_1, %arg126_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %convolution_15
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_43 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_43', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_43', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 129696}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_43(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(in_out_ptr0 + (x2), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fr/cfr4iflwk3jk3sek4qep4cukibveijggf7qiq5lo37jegm5wjo75.py
# Topologically Sorted Source Nodes: [x_135, x_136, x_137], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_135 => convolution_16
#   x_136 => permute_60
#   x_137 => add_60, add_61, mul_79, mul_80, rsqrt_16, sub_18, var_mean_16
# Graph fragment:
#   %buf167 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=buf167]
#   %arg128_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %getitem_44 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 64]cuda:0" = PlaceHolder[target=getitem_44]
#   %buf169 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 64]cuda:0" = PlaceHolder[target=buf169]
#   %arg129_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg129_1]
#   %arg130_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg130_1]
#   %convolution_16 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%convolution_15, %arg127_1, %arg128_1, [1, 1], [4, 4], [1, 1], False, [0, 0], 168), kwargs = {})
#   %permute_60 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_16, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_60, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_60, %getitem_44), kwargs = {})
#   %add_60 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_43, 1e-06), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_60,), kwargs = {})
#   %mul_79 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_16), kwargs = {})
#   %mul_80 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_79, %arg129_1), kwargs = {})
#   %add_61 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_80, %arg130_1), kwargs = {})
#   return %getitem_44,%buf169,%add_61
triton_per_fused_convolution_native_layer_norm_permute_44 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_44', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 131040}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_44(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 168, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 168.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-06, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 168*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vx/cvxbpimbmrtvvotsalepinxfvuzlpghjdrdondk6b3s4b2p6jlyg.py
# Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_138 => add_tensor_5, view_72
#   x_139 => add_62, erf_10, mul_81, mul_82, mul_83
# Graph fragment:
#   %arg132_1 : Tensor "f32[672][1]cuda:0" = PlaceHolder[target=arg132_1]
#   %mm_default_3 : Tensor "f32[64, 672][672, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %add_tensor_5 : Tensor "f32[64, 672][672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg132_1, %mm_default_3), kwargs = {})
#   %view_72 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 8, 8, 672]), kwargs = {})
#   %mul_81 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_72, 0.5), kwargs = {})
#   %mul_82 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_72, 0.7071067811865476), kwargs = {})
#   %erf_10 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_82,), kwargs = {})
#   %add_62 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_10, 1), kwargs = {})
#   %mul_83 : Tensor "f32[1, 8, 8, 672][43008, 5376, 672, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_81, %add_62), kwargs = {})
#   return %mul_83
triton_poi_fused__unsafe_view_addmm_gelu_45 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 518784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_45(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 43008
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 672)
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


# kernel path: /workspace/work/survey/cache/ep/cepwn3zrwmi7mvf3c6ups3v7fxf63o7d44qnpef7recyvjorpero.py
# Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
# Source node to ATen node mapping:
#   x_141 => add_tensor_4, view_74
#   x_143 => mul_84
#   x_144 => permute_63
#   x_145 => add_63
# Graph fragment:
#   %convolution_15 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=convolution_15]
#   %arg135_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg135_1]
#   %arg134_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg134_1]
#   %mm_default_2 : Tensor "f32[64, 168][168, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %add_tensor_4 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg134_1, %mm_default_2), kwargs = {})
#   %view_74 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 8, 8, 168]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg135_1, %view_74), kwargs = {})
#   %permute_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_84, [0, 3, 1, 2]), kwargs = {})
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_15, %permute_63), kwargs = {})
#   return %add_63
triton_poi_fused__unsafe_view_add_addmm_mul_permute_46 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_mul_permute_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_mul_permute_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 173376}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_mul_permute_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, XBLOCK : tl.constexpr):
    xnumel = 10752
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 168)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x2), xmask)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tl.store(in_out_ptr0 + (x2), tmp6, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/m2/cm2lh5iyfjnpa5ilrilnawuxkurdnmwltynnskinvmokajn5d34z.py
# Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_2 => split_2
#   sp_7 => convolution_17
#   sp_8 => add_64
#   x_141 => add_tensor_4, view_74
#   x_143 => mul_84
#   x_144 => permute_63
#   x_145 => add_63
# Graph fragment:
#   %buf176 : Tensor "f32[1, 42, 8, 8][2688, 64, 8, 1]cuda:0" = PlaceHolder[target=buf176]
#   %arg137_1 : Tensor "f32[42][1]cuda:0" = PlaceHolder[target=arg137_1]
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=add_63]
#   %add_tensor_4 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg134_1, %mm_default_2), kwargs = {})
#   %view_74 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 8, 8, 168]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg135_1, %view_74), kwargs = {})
#   %permute_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_84, [0, 3, 1, 2]), kwargs = {})
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_15, %permute_63), kwargs = {})
#   %split_2 : [num_users=4] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_63, 42, 1), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_45, %arg136_1, %arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_64 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_17, %getitem_46), kwargs = {})
#   return %add_64,%convolution_17
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_47 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_47', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 64, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 53760, 'x': 10920}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_47(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 42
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
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (42 + y0 + 168*x1), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tl.store(out_ptr0 + (y0 + 42*x1), tmp4, xmask & ymask)
    tl.store(out_ptr1 + (y0 + 168*x1), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pv/cpvmyykmevbnysbnr55ysuy5belscevwoosnodxgzdn7xisv7eq4.py
# Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_2 => split_2
#   sp_10 => add_65
#   sp_7 => convolution_17
#   sp_8 => add_64
#   sp_9 => convolution_18
#   x_141 => add_tensor_4, view_74
#   x_143 => mul_84
#   x_144 => permute_63
#   x_145 => add_63
# Graph fragment:
#   %buf178 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0" = PlaceHolder[target=buf178]
#   %arg139_1 : Tensor "f32[42][1]cuda:0" = PlaceHolder[target=arg139_1]
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=add_63]
#   %add_tensor_4 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg134_1, %mm_default_2), kwargs = {})
#   %view_74 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 8, 8, 168]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg135_1, %view_74), kwargs = {})
#   %permute_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_84, [0, 3, 1, 2]), kwargs = {})
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_15, %permute_63), kwargs = {})
#   %split_2 : [num_users=4] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_63, 42, 1), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_45, %arg136_1, %arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_64 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_17, %getitem_46), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_64, %arg138_1, %arg139_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_65 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_18, %getitem_47), kwargs = {})
#   return %add_65,%convolution_18
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_48 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 64680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_48(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 42)
    x1 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (84 + x0 + 168*x1), xmask)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tl.store(out_ptr0 + (x2), tmp4, xmask)
    tl.store(out_ptr1 + (x0 + 168*x1), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zd/czdn6ty43orjlwi2fwtjs2qdvdji55a4bdiv6bycrdjw2ueau3et.py
# Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10, sp_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
# Source node to ATen node mapping:
#   chunk_2 => split_2
#   sp_10 => add_65
#   sp_11 => convolution_19
#   sp_7 => convolution_17
#   sp_8 => add_64
#   sp_9 => convolution_18
#   x_141 => add_tensor_4, view_74
#   x_143 => mul_84
#   x_144 => permute_63
#   x_145 => add_63
# Graph fragment:
#   %buf180 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0" = PlaceHolder[target=buf180]
#   %arg141_1 : Tensor "f32[42][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %add_tensor_4 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg134_1, %mm_default_2), kwargs = {})
#   %view_74 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 8, 8, 168]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg135_1, %view_74), kwargs = {})
#   %permute_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_84, [0, 3, 1, 2]), kwargs = {})
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_15, %permute_63), kwargs = {})
#   %split_2 : [num_users=4] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_63, 42, 1), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_45, %arg136_1, %arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_64 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_17, %getitem_46), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_64, %arg138_1, %arg139_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_65 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_18, %getitem_47), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_65, %arg140_1, %arg141_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   return %convolution_19
triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_49 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32424}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_49(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 42)
    x1 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x0 + 168*x1), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/px/cpxxsk4e6ybc4wlgx35gifpz5gbvm34kvjwo4ihxvopiq2b7ob4s.py
# Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10, sp_11, x_146], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat]
# Source node to ATen node mapping:
#   chunk_2 => split_2
#   sp_10 => add_65
#   sp_11 => convolution_19
#   sp_7 => convolution_17
#   sp_8 => add_64
#   sp_9 => convolution_18
#   x_141 => add_tensor_4, view_74
#   x_143 => mul_84
#   x_144 => permute_63
#   x_145 => add_63
#   x_146 => cat_5
# Graph fragment:
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=add_63]
#   %add_tensor_4 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg134_1, %mm_default_2), kwargs = {})
#   %view_74 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 8, 8, 168]), kwargs = {})
#   %mul_84 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg135_1, %view_74), kwargs = {})
#   %permute_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_84, [0, 3, 1, 2]), kwargs = {})
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_15, %permute_63), kwargs = {})
#   %split_2 : [num_users=4] = call_function[target=torch.ops.aten.split.Tensor](args = (%add_63, 42, 1), kwargs = {})
#   %convolution_17 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%getitem_45, %arg136_1, %arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_64 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_17, %getitem_46), kwargs = {})
#   %convolution_18 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.convolution.default](args = (%add_64, %arg138_1, %arg139_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %add_65 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution_18, %getitem_47), kwargs = {})
#   %convolution_19 : Tensor "f32[1, 42, 8, 8][2688, 1, 336, 42]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%add_65, %arg140_1, %arg141_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42), kwargs = {})
#   %cat_5 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%convolution_17, %convolution_18, %convolution_19, %getitem_48], 1), kwargs = {})
#   return %buf184
triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_50 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_50', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 32256}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_50(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2688
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 42)
    x1 = xindex // 42
    tmp0 = tl.load(in_ptr0 + (126 + x0 + 168*x1), xmask)
    tl.store(out_ptr0 + (x0 + 168*x1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ui/cuivh2w7w4vuoetlu5dtjzrm2inl3qy5jddjo6s2u73t3ehksw32.py
# Topologically Sorted Source Nodes: [reshape_9, x_147, layer_norm_17], Original ATen: [aten.view, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_17 => add_66, add_67, mul_85, mul_86, rsqrt_17, sub_19, var_mean_17
#   reshape_9 => view_75
#   x_147 => permute_64
# Graph fragment:
#   %cat_5 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=cat_5]
#   %getitem_50 : Tensor "f32[1, 64, 1][64, 1, 64]cuda:0" = PlaceHolder[target=getitem_50]
#   %buf187 : Tensor "f32[1, 64, 1][64, 1, 64]cuda:0" = PlaceHolder[target=buf187]
#   %arg143_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg143_1]
#   %arg144_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg144_1]
#   %view_75 : Tensor "f32[1, 168, 64][10752, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [1, 168, 64]), kwargs = {})
#   %permute_64 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_75, [0, 2, 1]), kwargs = {})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_64, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_64, %getitem_50), kwargs = {})
#   %add_66 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_49, 1e-06), kwargs = {})
#   %rsqrt_17 : Tensor "f32[1, 64, 1][64, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_85 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_17), kwargs = {})
#   %mul_86 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_85, %arg143_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_86, %arg144_1), kwargs = {})
#   return %getitem_50,%buf187,%add_67
triton_per_fused_native_layer_norm_permute_view_51 = async_compile.triton('triton_per_fused_native_layer_norm_permute_view_51', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_native_layer_norm_permute_view_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 130368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_native_layer_norm_permute_view_51(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 168, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 168.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-06, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 168*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/p2/cp25c6vcdhbmlhomb4u46xjqwirl4xlgppbyzj5p6xew7xvyifzu.py
# Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, normalize_4], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_26 => view_77
#   normalize_4 => clamp_min_4, div_12, expand_12, pow_10, pow_11, sum_7
#   qkv_2 => permute_66
#   reshape_10 => view_78
#   unbind_2 => unbind_2
# Graph fragment:
#   %addmm_24 : Tensor "f32[64, 504][504, 1]cuda:0" = PlaceHolder[target=addmm_24]
#   %sum_7 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=sum_7]
#   %view_77 : Tensor "f32[1, 64, 504][32256, 504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_24, [1, 64, 504]), kwargs = {})
#   %view_78 : Tensor "f32[1, 64, 3, 4, 42][32256, 504, 168, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_77, [1, 64, 3, 4, -1]), kwargs = {})
#   %permute_66 : Tensor "f32[3, 1, 4, 42, 64][168, 32256, 42, 1, 504]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_78, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_66,), kwargs = {})
#   %pow_10 : Tensor "f32[1, 4, 42, 64][10752, 42, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_51, 2.0), kwargs = {})
#   %sum_7 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_10, [3], True), kwargs = {})
#   %pow_11 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_7, 0.5), kwargs = {})
#   %clamp_min_4 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_11, 1e-12), kwargs = {})
#   %expand_12 : Tensor "f32[1, 4, 42, 64][168, 42, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min_4, [1, 4, 42, 64]), kwargs = {})
#   %div_12 : Tensor "f32[1, 4, 42, 64][10752, 42, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_51, %expand_12), kwargs = {})
#   return %sum_7,%expand_14
triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_52 = async_compile.triton('triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_52', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_52', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 43008, 'r0_': 86016}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_52(in_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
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
    tmp0 = tl.load(in_ptr0 + (x0 + 504*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp6 = tl.sqrt_rn(tmp5)
    tmp7 = tl.full([1, 1], 1e-12, tl.float32)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = (tmp0 / tmp8)
    tl.store(out_ptr1 + (r0_1 + 64*x0), tmp9, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nq/cnqh7x5cnzvt5k6wy2lnruuooifjphscqx4dyjzbi3lhopkbak3u.py
# Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, normalize_5], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
# Source node to ATen node mapping:
#   linear_26 => view_77
#   normalize_5 => clamp_min_5, div_13, expand_13, pow_12, pow_13, sum_8
#   qkv_2 => permute_66
#   reshape_10 => view_78
#   unbind_2 => unbind_2
# Graph fragment:
#   %addmm_24 : Tensor "f32[64, 504][504, 1]cuda:0" = PlaceHolder[target=addmm_24]
#   %sum_8 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=sum_8]
#   %view_77 : Tensor "f32[1, 64, 504][32256, 504, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_24, [1, 64, 504]), kwargs = {})
#   %view_78 : Tensor "f32[1, 64, 3, 4, 42][32256, 504, 168, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_77, [1, 64, 3, 4, -1]), kwargs = {})
#   %permute_66 : Tensor "f32[3, 1, 4, 42, 64][168, 32256, 42, 1, 504]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_78, [2, 0, 3, 4, 1]), kwargs = {})
#   %unbind_2 : [num_users=3] = call_function[target=torch.ops.aten.unbind.int](args = (%permute_66,), kwargs = {})
#   %pow_12 : Tensor "f32[1, 4, 42, 64][10752, 42, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%getitem_52, 2.0), kwargs = {})
#   %sum_8 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%pow_12, [3], True), kwargs = {})
#   %pow_13 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%sum_8, 0.5), kwargs = {})
#   %clamp_min_5 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clamp_min.default](args = (%pow_13, 1e-12), kwargs = {})
#   %expand_13 : Tensor "f32[1, 4, 42, 64][168, 42, 1, 0]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%clamp_min_5, [1, 4, 42, 64]), kwargs = {})
#   %div_13 : Tensor "f32[1, 4, 42, 64][10752, 42, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%getitem_52, %expand_13), kwargs = {})
#   return %sum_8,%div_13
triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_53 = async_compile.triton('triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_53', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_53', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 43008, 'r0_': 86016}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_53(in_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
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
    tmp0 = tl.load(in_ptr0 + (168 + x0 + 504*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tmp0 * tmp0
    tmp2 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp4 = tl.where(xmask, tmp2, 0)
    tmp5 = tl.sum(tmp4, 1)[:, None].to(tl.float32)
    tmp6 = tl.sqrt_rn(tmp5)
    tmp7 = tl.full([1, 1], 1e-12, tl.float32)
    tmp8 = tl.maximum(tmp6, tmp7, tl.PropagateNan.ALL)
    tmp9 = (tmp0 / tmp8)
    tl.store(out_ptr1 + (r0_1 + 64*x0), tmp9, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/er/cerwym3ydxd7v6dpdj74avyvca2b2b4r4gwc33qzvxpt5kmzscy5.py
# Topologically Sorted Source Nodes: [matmul_4, attn_7], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
# Source node to ATen node mapping:
#   attn_7 => div_14, exp_2, sum_9, where_self_1
#   matmul_4 => view_81
# Graph fragment:
#   %bmm_4 : Tensor "f32[4, 42, 42][1764, 42, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %arg147_1 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=arg147_1]
#   %any_dims : Tensor "b8[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=any_dims]
#   %amax_default : Tensor "f32[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=amax_default]
#   %amax_default_1 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=amax_default_1]
#   %exp_2 : Tensor "f32[1, 4, 42, 42][7168, 1792, 42, 1]cuda:0" = PlaceHolder[target=exp_2]
#   %sum_9 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 168]cuda:0" = PlaceHolder[target=sum_9]
#   %view_81 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [1, 4, 42, 42]), kwargs = {})
#   %mul_tensor : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_81, %arg147_1), kwargs = {})
#   %eq_tensor : Tensor "b8[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%mul_tensor, %mul_tensor), kwargs = {})
#   %abs_default : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%mul_tensor,), kwargs = {})
#   %ne_scalar : Tensor "b8[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_default, inf), kwargs = {})
#   %mul_tensor_4 : Tensor "b8[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_tensor, %ne_scalar), kwargs = {})
#   %logical_not_default : Tensor "b8[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_tensor_4,), kwargs = {})
#   %any_dims : Tensor "b8[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_default, [-1], True), kwargs = {})
#   %logical_not_default_1 : Tensor "b8[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_dims,), kwargs = {})
#   %ge_scalar : Tensor "b8[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%arg147_1, 0), kwargs = {})
#   %scalar_tensor_default : Tensor "f32[][]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.scalar_tensor.default](args = (1,), kwargs = {dtype: torch.float32, device: cuda:0, pin_memory: False})
#   %neg_default : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%scalar_tensor_default,), kwargs = {})
#   %where_self : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.where.self](args = (%ge_scalar, %scalar_tensor_default, %neg_default), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_81, %where_self), kwargs = {})
#   %amax_default : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_1, [-1], True), kwargs = {})
#   %sub_tensor : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_1, %amax_default), kwargs = {})
#   %mul_tensor_2 : Tensor "f32[4, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%where_self, %arg147_1), kwargs = {})
#   %mul_tensor_3 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_tensor, %mul_tensor_2), kwargs = {})
#   %amax_default_1 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor, [-1], True), kwargs = {})
#   %sub_tensor_1 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor, %amax_default_1), kwargs = {})
#   %where_self_1 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_not_default_1, %mul_tensor_3, %sub_tensor_1), kwargs = {})
#   %exp_2 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%where_self_1,), kwargs = {})
#   %sum_9 : Tensor "f32[1, 4, 42, 1][168, 42, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp_2, [-1], True), kwargs = {})
#   %div_14 : Tensor "f32[1, 4, 42, 42][7056, 1764, 42, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_2, %sum_9), kwargs = {})
#   return %any_dims,%amax_default,%amax_default_1,%exp_2,%sum_9,%expand_16
triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_54 = async_compile.triton('triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_54', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_54', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 84672}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_54(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
    r0_numel = 42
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
    x3 = xindex
    x1 = xindex // 42
    x0 = (xindex % 42)
    tmp0 = tl.load(in_ptr0 + (r0_2 + 42*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x1), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1, 1], float("inf"), tl.float32)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, False)
    tmp12 = triton_helpers.any(tmp11, 1)[:, None].to(tl.int1)
    tmp13 = tl.full([1, 1], 0.0, tl.float32)
    tmp14 = tmp1 >= tmp13
    tmp15 = tl.full([1, 1], 1.0, tl.float32)
    tmp16 = tl.full([1, 1], -1.0, tl.float32)
    tmp17 = tl.where(tmp14, tmp15, tmp16)
    tmp18 = tmp0 * tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(r0_mask & xmask, tmp19, float("-inf"))
    tmp22 = triton_helpers.max2(tmp21, 1)[:, None].to(tl.float32)
    tmp23 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(r0_mask & xmask, tmp23, float("-inf"))
    tmp26 = triton_helpers.max2(tmp25, 1)[:, None].to(tl.float32)
    tmp27 = tmp12 == 0
    tmp28 = tmp18 - tmp22
    tmp29 = tmp17 * tmp1
    tmp30 = tmp28 * tmp29
    tmp31 = tmp2 - tmp26
    tmp32 = tl.where(tmp27, tmp30, tmp31)
    tmp33 = libdevice.exp(tmp32)
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
    tmp36 = tl.where(r0_mask & xmask, tmp34, 0)
    tmp37 = tl.sum(tmp36, 1)[:, None].to(tl.float32)
    tmp38 = (tmp33 / tmp37)
    tl.store(in_out_ptr0 + (r0_2 + 42*x0 + 1792*x1), tmp38, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/re/creijrsl3vs4xfs3qo3c6bjpggulu56dbix24v74cpbdiwc62y54.py
# Topologically Sorted Source Nodes: [reshape_9, x_147, x_150, mul_19, x_152, x_153, x_154], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm]
# Source node to ATen node mapping:
#   mul_19 => mul_88
#   reshape_9 => view_75
#   x_147 => permute_64
#   x_150 => add_68, view_87
#   x_152 => add_69
#   x_153 => view_88
#   x_154 => add_70, add_71, mul_89, mul_90, rsqrt_18, sub_21, var_mean_18
# Graph fragment:
#   %cat_5 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=cat_5]
#   %arg142_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg142_1]
#   %mm_2 : Tensor "f32[64, 168][168, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %arg149_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %getitem_55 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 64]cuda:0" = PlaceHolder[target=getitem_55]
#   %buf205 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 64]cuda:0" = PlaceHolder[target=buf205]
#   %arg150_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %arg151_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %view_75 : Tensor "f32[1, 168, 64][10752, 1, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_5, [1, 168, 64]), kwargs = {})
#   %permute_64 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_75, [0, 2, 1]), kwargs = {})
#   %view_87 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 64, 168]), kwargs = {})
#   %add_68 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_87, %arg149_1), kwargs = {})
#   %mul_88 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg142_1, %add_68), kwargs = {})
#   %add_69 : Tensor "f32[1, 64, 168][10752, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%permute_64, %mul_88), kwargs = {})
#   %view_88 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_69, [1, 8, 8, 168]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_88, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_21 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_88, %getitem_55), kwargs = {})
#   %add_70 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 8, 8, 1][64, 8, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_70,), kwargs = {})
#   %mul_89 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_21, %rsqrt_18), kwargs = {})
#   %mul_90 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_89, %arg150_1), kwargs = {})
#   %add_71 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_90, %arg151_1), kwargs = {})
#   return %getitem_55,%buf205,%add_71
triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_55 = async_compile.triton('triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_55', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_55', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 174720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_55(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_out_ptr0 + (r0_1 + 168*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(r0_mask & xmask, tmp7, 0)
    tmp10 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = (tl.full([1, 1], 168, tl.int32)).to(tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tmp7 - tmp15
    tmp17 = tmp16 * tmp16
    tmp18 = tl.broadcast_to(tmp17, [XBLOCK, R0_BLOCK])
    tmp20 = tl.where(r0_mask & xmask, tmp18, 0)
    tmp21 = tl.sum(tmp20, 1)[:, None].to(tl.float32)
    tmp22 = tmp6 - tmp15
    tmp23 = tl.full([1, 1], 168.0, tl.float32)
    tmp24 = (tmp21 / tmp23)
    tmp25 = tl.full([1, 1], 1e-06, tl.float32)
    tmp26 = tmp24 + tmp25
    tmp27 = libdevice.rsqrt(tmp26)
    tmp28 = tmp22 * tmp27
    tmp30 = tmp28 * tmp29
    tmp32 = tmp30 + tmp31
    tl.store(in_out_ptr0 + (r0_1 + 168*x0), tmp32, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uz/cuzecg6d7bn2254iziz4fhsm7lsfosjs33qjuun7vhglvuev3q4i.py
# Topologically Sorted Source Nodes: [x_158, x_160, x_161, x_162, x_163], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.mean]
# Source node to ATen node mapping:
#   x_158 => add_tensor_2, view_92
#   x_160 => mul_94
#   x_161 => permute_72
#   x_162 => add_73
#   x_163 => mean
# Graph fragment:
#   %add_63 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0" = PlaceHolder[target=add_63]
#   %arg156_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %arg155_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %mm_default : Tensor "f32[64, 168][168, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %buf211 : Tensor "f32[1, 168, 1, 1][168, 1, 168, 168]cuda:0" = PlaceHolder[target=buf211]
#   %add_tensor_2 : Tensor "f32[64, 168][168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg155_1, %mm_default), kwargs = {})
#   %view_92 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [1, 8, 8, 168]), kwargs = {})
#   %mul_94 : Tensor "f32[1, 8, 8, 168][10752, 1344, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%arg156_1, %view_92), kwargs = {})
#   %permute_72 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul_94, [0, 3, 1, 2]), kwargs = {})
#   %add_73 : Tensor "f32[1, 168, 8, 8][10752, 1, 1344, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_63, %permute_72), kwargs = {})
#   %mean : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%add_73, [-1, -2], True), kwargs = {})
#   return %buf211,%mean
triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_56 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_56', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_56', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 88704, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_56(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 168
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
    tmp0 = tl.load(in_ptr0 + (x0 + 168*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr3 + (x0 + 168*r0_1), xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp1 * tmp4
    tmp6 = tmp0 + tmp5
    tmp7 = tl.broadcast_to(tmp6, [XBLOCK, R0_BLOCK])
    tmp9 = tl.where(xmask, tmp7, 0)
    tmp10 = tl.sum(tmp9, 1)[:, None].to(tl.float32)
    tmp11 = tl.full([1, 1], 64.0, tl.float32)
    tmp12 = (tmp10 / tmp11)
    tl.store(in_out_ptr0 + (x0), tmp12, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y3/cy3ezw5l2bsmkz5yyetr67up2fkr5pmlnm3h5c52dtyyuc5oitx2.py
# Topologically Sorted Source Nodes: [x_163, x_164, x_165], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_163 => as_strided
#   x_164 => permute_73
#   x_165 => add_74, add_75, mul_95, mul_96, rsqrt_19, sub_22, var_mean_19
# Graph fragment:
#   %mean : Tensor "f32[1, 168, 1, 1][168, 1, 1, 1]cuda:0" = PlaceHolder[target=mean]
#   %getitem_57 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=getitem_57]
#   %buf214 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0" = PlaceHolder[target=buf214]
#   %arg157_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %arg158_1 : Tensor "f32[168][1]cuda:0" = PlaceHolder[target=arg158_1]
#   %as_strided : Tensor "f32[1, 168, 1, 1][168, 1, 168, 168]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.as_strided.default](args = (%mean, [1, 168, 1, 1], [168, 1, 168, 168]), kwargs = {})
#   %permute_73 : Tensor "f32[1, 1, 1, 168][168, 168, 168, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%as_strided, [0, 2, 3, 1]), kwargs = {})
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_73, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_22 : Tensor "f32[1, 1, 1, 168][168, 168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_73, %getitem_57), kwargs = {})
#   %add_74 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-06), kwargs = {})
#   %rsqrt_19 : Tensor "f32[1, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_74,), kwargs = {})
#   %mul_95 : Tensor "f32[1, 1, 1, 168][168, 168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_22, %rsqrt_19), kwargs = {})
#   %mul_96 : Tensor "f32[1, 1, 1, 168][168, 168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_95, %arg157_1), kwargs = {})
#   %add_75 : Tensor "f32[1, 1, 1, 168][168, 168, 168, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_96, %arg158_1), kwargs = {})
#   return %getitem_57,%buf214,%add_75
triton_per_fused_as_strided_native_layer_norm_permute_57 = async_compile.triton('triton_per_fused_as_strided_native_layer_norm_permute_57', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_as_strided_native_layer_norm_permute_57', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 3360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_as_strided_native_layer_norm_permute_57(in_out_ptr0, in_ptr0, in_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 168
    R0_BLOCK: tl.constexpr = 256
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
    tmp8 = (tl.full([1, 1], 168, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 168.0, tl.float32)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1 = args
        args.clear()
        assert_size_stride(arg2_1, (1, 3, 256, 256), (196608, 65536, 256, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 256, 256), (196608, 1, 768, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 65536, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (24, 3, 4, 4), (48, 16, 4, 1), 'input')
            buf1 = empty_strided_cuda((24, 3, 4, 4), (48, 1, 12, 3), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 72, 16, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 24, 64, 64), (98304, 1, 1536, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1), ((24, ), (24, ), (24, )), ((1, ), (1, ), (1, )), 'input')
            buf6 = reinterpret_tensor(buf2, (1, 64, 64, 24), (98304, 1536, 24, 1), 0); del buf2  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_2.run(buf6, arg1_1, arg3_1, arg4_1, 4096, 24, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            assert_size_stride(arg5_1, (24, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            buf7 = extern_kernels.convolution(reinterpret_tensor(buf6, (1, 24, 64, 64), (0, 1, 1536, 24), 0), arg5_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=24, bias=None)
            assert_tensor_metadata(buf7, (1, 24, 64, 64), (98304, 4096, 64, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg5_1
            assert_size_stride_grouped((arg6_1, arg7_1, arg8_1), ((24, ), (24, ), (24, )), ((1, ), (1, ), (1, )), 'input')
            buf11 = empty_strided_cuda((1, 64, 64, 24), (98304, 1536, 24, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_3.run(buf7, arg6_1, arg7_1, arg8_1, buf11, 4096, 24, stream=raw_stream0)
            del arg6_1
            del arg7_1
            del arg8_1
            del buf7
            assert_size_stride(arg9_1, (96, 24), (24, 1), 'input')
            buf12 = empty_strided_cuda((4096, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_3, x_4, x_5, x_6], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf11, (4096, 24), (24, 1), 0), reinterpret_tensor(arg9_1, (24, 96), (1, 24), 0), out=buf12)
            del arg9_1
            del buf11
            assert_size_stride(arg10_1, (96, ), (1, ), 'input')
            buf13 = reinterpret_tensor(buf12, (1, 64, 64, 96), (393216, 6144, 96, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [x_6, x_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf13, arg10_1, 393216, stream=raw_stream0)
            del arg10_1
            assert_size_stride(arg11_1, (24, 96), (96, 1), 'input')
            buf14 = empty_strided_cuda((4096, 24), (24, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_6, x_7, x_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf13, (4096, 96), (96, 1), 0), reinterpret_tensor(arg11_1, (96, 24), (1, 96), 0), out=buf14)
            del arg11_1
            assert_size_stride_grouped((arg13_1, arg12_1), ((24, ), (24, )), ((1, ), (1, )), 'input')
            buf15 = reinterpret_tensor(buf6, (1, 24, 64, 64), (98304, 1, 1536, 24), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [input_1, x, x_1, x_2, x_9, x_11, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.addmm, aten._unsafe_view, aten.mul, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_5.run(buf15, arg13_1, arg12_1, buf14, 98304, stream=raw_stream0)
            del arg12_1
            del arg13_1
            del buf14
            assert_size_stride(arg14_1, (24, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14], Original ATen: [aten.convolution]
            buf16 = extern_kernels.convolution(buf15, arg14_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=24, bias=None)
            assert_tensor_metadata(buf16, (1, 24, 64, 64), (98304, 1, 1536, 24), torch.float32, 'torch.ops.aten.convolution.default')
            del arg14_1
            assert_size_stride_grouped((arg15_1, arg16_1, arg17_1), ((24, ), (24, ), (24, )), ((1, ), (1, ), (1, )), 'input')
            buf20 = reinterpret_tensor(buf16, (1, 64, 64, 24), (98304, 1536, 24, 1), 0); del buf16  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_2.run(buf20, arg15_1, arg16_1, arg17_1, 4096, 24, stream=raw_stream0)
            del arg15_1
            del arg16_1
            del arg17_1
            assert_size_stride(arg18_1, (96, 24), (24, 1), 'input')
            buf21 = reinterpret_tensor(buf13, (4096, 96), (96, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [x_14, x_15, x_16, x_17], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf20, (4096, 24), (24, 1), 0), reinterpret_tensor(arg18_1, (24, 96), (1, 24), 0), out=buf21)
            del arg18_1
            del buf20
            assert_size_stride(arg19_1, (96, ), (1, ), 'input')
            buf22 = reinterpret_tensor(buf21, (1, 64, 64, 96), (393216, 6144, 96, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [x_17, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf22, arg19_1, 393216, stream=raw_stream0)
            del arg19_1
            assert_size_stride(arg20_1, (24, 96), (96, 1), 'input')
            buf23 = empty_strided_cuda((4096, 24), (24, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_17, x_18, x_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf22, (4096, 96), (96, 1), 0), reinterpret_tensor(arg20_1, (96, 24), (1, 96), 0), out=buf23)
            del arg20_1
            del buf22
            assert_size_stride_grouped((arg22_1, arg21_1, arg23_1, arg24_1), ((24, ), (24, ), (24, ), (24, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf27 = reinterpret_tensor(buf15, (1, 64, 64, 24), (98304, 1536, 24, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_6.run(buf27, arg22_1, arg21_1, buf23, arg23_1, arg24_1, 4096, 24, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del arg23_1
            del arg24_1
            del buf23
            assert_size_stride(arg25_1, (48, 24, 2, 2), (96, 4, 2, 1), 'input')
            buf28 = empty_strided_cuda((48, 24, 2, 2), (96, 1, 48, 24), torch.float32)
            # Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_7.run(arg25_1, buf28, 1152, 4, stream=raw_stream0)
            del arg25_1
            # Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            buf29 = extern_kernels.convolution(reinterpret_tensor(buf27, (1, 24, 64, 64), (0, 1, 1536, 24), 0), buf28, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf29, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del buf27
            del buf28
            assert_size_stride(arg26_1, (48, ), (1, ), 'input')
            buf30 = buf29; del buf29  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_22, x_23, x_24, x_25, x_26, x_27, input_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_8.run(buf30, arg26_1, 49152, stream=raw_stream0)
            del arg26_1
            assert_size_stride(arg27_1, (48, 1, 5, 5), (25, 25, 5, 1), 'input')
            # Topologically Sorted Source Nodes: [x_28], Original ATen: [aten.convolution]
            buf31 = extern_kernels.convolution(buf30, arg27_1, stride=(1, 1), padding=(2, 2), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=48, bias=None)
            assert_tensor_metadata(buf31, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg27_1
            assert_size_stride_grouped((arg28_1, arg29_1, arg30_1), ((48, ), (48, ), (48, )), ((1, ), (1, ), (1, )), 'input')
            buf35 = reinterpret_tensor(buf31, (1, 32, 32, 48), (49152, 1536, 48, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_9.run(buf35, arg28_1, arg29_1, arg30_1, 1024, 48, stream=raw_stream0)
            del arg28_1
            del arg29_1
            del arg30_1
            assert_size_stride(arg31_1, (192, 48), (48, 1), 'input')
            buf36 = empty_strided_cuda((1024, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28, x_29, x_30, x_31], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf35, (1024, 48), (48, 1), 0), reinterpret_tensor(arg31_1, (48, 192), (1, 48), 0), out=buf36)
            del arg31_1
            assert_size_stride(arg32_1, (192, ), (1, ), 'input')
            buf37 = reinterpret_tensor(buf36, (1, 32, 32, 192), (196608, 6144, 192, 1), 0); del buf36  # reuse
            # Topologically Sorted Source Nodes: [x_31, x_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf37, arg32_1, 196608, stream=raw_stream0)
            del arg32_1
            assert_size_stride(arg33_1, (48, 192), (192, 1), 'input')
            buf38 = reinterpret_tensor(buf35, (1024, 48), (48, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [x_31, x_32, x_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf37, (1024, 192), (192, 1), 0), reinterpret_tensor(arg33_1, (192, 48), (1, 192), 0), out=buf38)
            del arg33_1
            assert_size_stride_grouped((arg35_1, arg34_1), ((48, ), (48, )), ((1, ), (1, )), 'input')
            buf39 = buf30; del buf30  # reuse
            # Topologically Sorted Source Nodes: [x_34, x_36, x_37, x_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_11.run(buf39, arg35_1, arg34_1, buf38, 49152, stream=raw_stream0)
            del arg34_1
            del arg35_1
            assert_size_stride(arg36_1, (24, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_34, x_36, x_37, x_38, chunk, sp_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf40 = extern_kernels.convolution(reinterpret_tensor(buf39, (1, 24, 32, 32), (0, 1, 1536, 48), 0), arg36_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=24, bias=None)
            assert_tensor_metadata(buf40, (1, 24, 32, 32), (24576, 1024, 32, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg36_1
            buf41 = empty_strided_cuda((1, 32, 32, 32), (32768, 1, 1024, 32), torch.float32)
            # Topologically Sorted Source Nodes: [y_embed, getitem_2, add_3, truediv, y_embed_1, getitem_5, arange, dim_t, div, mul_5, truediv_2, dim_t_1, pos_y], Original ATen: [aten.cumsum, aten.slice, aten.add, aten.div, aten.mul, aten.unsqueeze, aten.arange, aten._to_copy, aten.pow]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_12.run(buf41, 32768, stream=raw_stream0)
            buf42 = empty_strided_cuda((1, 32, 32, 32), (32768, 1, 1024, 32), torch.float32)
            # Topologically Sorted Source Nodes: [arange, dim_t, div, mul_5, truediv_2, dim_t_1, x_embed, getitem_3, add_4, truediv_1, x_embed_1, getitem_4, pos_x], Original ATen: [aten.arange, aten._to_copy, aten.div, aten.mul, aten.pow, aten.cumsum, aten.slice, aten.add, aten.unsqueeze]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_arange_cumsum_div_mul_pow_slice_unsqueeze_13.run(buf42, 32768, stream=raw_stream0)
            buf43 = empty_strided_cuda((1, 32, 32, 64), (65536, 1, 2048, 32), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_8, sin_1, stack_1, getitem_9, cos_1, pos_y_1, getitem_6, sin, stack, getitem_7, cos, pos_x_1, cat_1], Original ATen: [aten.slice, aten.sin, aten.stack, aten.cos, aten.view, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_cat_cos_sin_slice_stack_view_14.run(buf41, buf42, buf43, 65536, stream=raw_stream0)
            del buf41
            del buf42
            buf44 = empty_strided_cuda((1, 64, 32, 32), (65536, 1, 2048, 64), torch.float32)
            # Topologically Sorted Source Nodes: [pos, pos_1], Original ATen: [aten.permute, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_15.run(buf43, buf44, 64, 32, 32, stream=raw_stream0)
            del buf43
            assert_size_stride(arg38_1, (48, 64, 1, 1), (64, 1, 1, 1), 'input')
            # Topologically Sorted Source Nodes: [pos, pos_1], Original ATen: [aten.permute, aten.convolution]
            buf45 = extern_kernels.convolution(buf44, arg38_1, stride=(1, 1), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf45, (1, 48, 32, 32), (49152, 1, 1536, 48), torch.float32, 'torch.ops.aten.convolution.default')
            del arg38_1
            del buf44
            assert_size_stride_grouped((arg37_1, arg39_1, arg41_1, arg42_1), ((24, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf46 = reinterpret_tensor(buf45, (1, 1024, 48), (49152, 48, 1), 0); del buf45  # reuse
            buf50 = reinterpret_tensor(buf38, (1, 1024, 48), (49152, 48, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [x_34, x_36, x_37, x_38, chunk, sp_1, x_39, reshape, x_40, pos, pos_1, reshape_1, pos_encoding, x_41, layer_norm_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat, aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_convolution_mul_native_layer_norm_permute_split_view_16.run(buf46, buf40, arg37_1, buf39, arg39_1, arg41_1, arg42_1, buf50, 1024, 48, stream=raw_stream0)
            del arg37_1
            del arg39_1
            del arg41_1
            del arg42_1
            del buf40
            assert_size_stride_grouped((arg44_1, arg43_1), ((144, ), (144, 48)), ((1, ), (48, 1)), 'input')
            buf51 = empty_strided_cuda((1024, 144), (144, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_5, linear_6], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg44_1, reinterpret_tensor(buf50, (1024, 48), (48, 1), 0), reinterpret_tensor(arg43_1, (48, 144), (1, 48), 0), alpha=1, beta=1, out=buf51)
            del arg43_1
            del arg44_1
            buf52 = empty_strided_cuda((1, 4, 12, 1, 8), (384, 12, 1, 384, 48), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_17.run(buf51, buf52, 384, 128, stream=raw_stream0)
            buf53 = empty_strided_cuda((1, 4, 12, 1), (48, 12, 1, 48), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18.run(buf52, buf53, 48, 8, stream=raw_stream0)
            buf54 = buf52; del buf52  # reuse
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_19.run(buf51, buf54, 384, 128, stream=raw_stream0)
            buf55 = empty_strided_cuda((1, 4, 12, 1), (48, 12, 1, 48), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_18.run(buf54, buf55, 48, 8, stream=raw_stream0)
            del buf54
            buf56 = reinterpret_tensor(buf50, (1, 4, 12, 1024), (49152, 12288, 1024, 1), 0); del buf50  # reuse
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_20.run(buf51, buf53, buf56, 48, 1024, stream=raw_stream0)
            del buf53
            buf57 = empty_strided_cuda((1, 4, 12, 1024), (49152, 12288, 1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_21.run(buf51, buf55, buf57, 48, 1024, stream=raw_stream0)
            del buf55
            buf58 = empty_strided_cuda((4, 12, 12), (144, 12, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, normalize, matmul, normalize_1, transpose], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf56, (4, 12, 1024), (12288, 1024, 1), 0), reinterpret_tensor(buf57, (4, 1024, 12), (12288, 1, 1024), 0), out=buf58)
            assert_size_stride(arg45_1, (4, 1, 1), (1, 1, 1), 'input')
            buf62 = reinterpret_tensor(buf58, (1, 4, 12, 12), (576, 144, 12, 1), 0); del buf58  # reuse
            buf64 = buf62; del buf62  # reuse
            # Topologically Sorted Source Nodes: [matmul, attn_1], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_22.run(buf64, arg45_1, 48, 12, stream=raw_stream0)
            del arg45_1
            buf65 = reinterpret_tensor(buf57, (4, 12, 1024), (12288, 1024, 1), 0); del buf57  # reuse
            # Topologically Sorted Source Nodes: [linear_6, reshape_2, qkv, unbind, attn_1, x_42], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf64, (4, 12, 12), (144, 12, 1), 0), reinterpret_tensor(buf51, (4, 12, 1024), (12, 1, 144), 96), out=buf65)
            del buf51
            del buf64
            assert_size_stride(arg46_1, (48, 48), (48, 1), 'input')
            buf66 = reinterpret_tensor(buf56, (1024, 48), (48, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [x_42, permute_14, x_43, x_44], Original ATen: [aten.view, aten.permute, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf65, (1024, 48), (1, 1024), 0), reinterpret_tensor(arg46_1, (48, 48), (1, 48), 0), out=buf66)
            del arg46_1
            del buf65
            assert_size_stride_grouped((arg40_1, arg47_1, arg48_1, arg49_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = reinterpret_tensor(buf46, (1, 32, 32, 48), (49152, 1536, 48, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [x_44, mul_7, x_46, x_47, x_48], Original ATen: [aten._unsafe_view, aten.add, aten.mul, aten.view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mul_native_layer_norm_view_23.run(buf70, arg40_1, buf66, arg47_1, arg48_1, arg49_1, 1024, 48, stream=raw_stream0)
            del arg40_1
            del arg47_1
            del arg48_1
            del arg49_1
            del buf66
            assert_size_stride(arg50_1, (192, 48), (48, 1), 'input')
            buf71 = reinterpret_tensor(buf37, (1024, 192), (192, 1), 0); del buf37  # reuse
            # Topologically Sorted Source Nodes: [x_44, mul_7, x_46, x_47, x_48, x_49], Original ATen: [aten._unsafe_view, aten.add, aten.mul, aten.view, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf70, (1024, 48), (48, 1), 0), reinterpret_tensor(arg50_1, (48, 192), (1, 48), 0), out=buf71)
            del arg50_1
            assert_size_stride(arg51_1, (192, ), (1, ), 'input')
            buf72 = reinterpret_tensor(buf71, (1, 32, 32, 192), (196608, 6144, 192, 1), 0); del buf71  # reuse
            # Topologically Sorted Source Nodes: [x_49, x_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf72, arg51_1, 196608, stream=raw_stream0)
            del arg51_1
            assert_size_stride(arg52_1, (48, 192), (192, 1), 'input')
            buf73 = reinterpret_tensor(buf70, (1024, 48), (48, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [x_49, x_50, x_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf72, (1024, 192), (192, 1), 0), reinterpret_tensor(arg52_1, (192, 48), (1, 192), 0), out=buf73)
            del arg52_1
            del buf72
            assert_size_stride_grouped((arg54_1, arg53_1, arg55_1, arg56_1), ((48, ), (48, ), (48, ), (48, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf77 = reinterpret_tensor(buf39, (1, 32, 32, 48), (49152, 1536, 48, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_24.run(buf77, arg54_1, arg53_1, buf73, arg55_1, arg56_1, 1024, 48, stream=raw_stream0)
            del arg53_1
            del arg54_1
            del arg55_1
            del arg56_1
            del buf73
            assert_size_stride(arg57_1, (88, 48, 2, 2), (192, 4, 2, 1), 'input')
            buf78 = empty_strided_cuda((88, 48, 2, 2), (192, 1, 96, 48), torch.float32)
            # Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58, x_59, input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_25.run(arg57_1, buf78, 4224, 4, stream=raw_stream0)
            del arg57_1
            # Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58, x_59, input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            buf79 = extern_kernels.convolution(reinterpret_tensor(buf77, (1, 48, 32, 32), (0, 1, 1536, 48), 0), buf78, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf79, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del buf77
            del buf78
            assert_size_stride(arg58_1, (88, ), (1, ), 'input')
            buf80 = buf79; del buf79  # reuse
            # Topologically Sorted Source Nodes: [x_52, x_54, x_55, x_56, x_57, x_58, x_59, input_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_26.run(buf80, arg58_1, 22528, stream=raw_stream0)
            del arg58_1
            assert_size_stride(arg59_1, (88, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_60], Original ATen: [aten.convolution]
            buf81 = extern_kernels.convolution(buf80, arg59_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=88, bias=None)
            assert_tensor_metadata(buf81, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del arg59_1
            assert_size_stride_grouped((arg60_1, arg61_1, arg62_1), ((88, ), (88, ), (88, )), ((1, ), (1, ), (1, )), 'input')
            buf85 = reinterpret_tensor(buf81, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [x_60, x_61, x_62], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_27.run(buf85, arg60_1, arg61_1, arg62_1, 256, 88, stream=raw_stream0)
            del arg60_1
            del arg61_1
            del arg62_1
            assert_size_stride(arg63_1, (352, 88), (88, 1), 'input')
            buf86 = empty_strided_cuda((256, 352), (352, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_60, x_61, x_62, x_63], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf85, (256, 88), (88, 1), 0), reinterpret_tensor(arg63_1, (88, 352), (1, 88), 0), out=buf86)
            del arg63_1
            assert_size_stride(arg64_1, (352, ), (1, ), 'input')
            buf87 = reinterpret_tensor(buf86, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [x_63, x_64], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf87, arg64_1, 90112, stream=raw_stream0)
            del arg64_1
            assert_size_stride(arg65_1, (88, 352), (352, 1), 'input')
            buf88 = reinterpret_tensor(buf85, (256, 88), (88, 1), 0); del buf85  # reuse
            # Topologically Sorted Source Nodes: [x_63, x_64, x_66], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf87, (256, 352), (352, 1), 0), reinterpret_tensor(arg65_1, (352, 88), (1, 352), 0), out=buf88)
            del arg65_1
            assert_size_stride_grouped((arg67_1, arg66_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf89 = buf80; del buf80  # reuse
            # Topologically Sorted Source Nodes: [x_66, x_68, x_69, x_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_29.run(buf89, arg67_1, arg66_1, buf88, 22528, stream=raw_stream0)
            del arg66_1
            del arg67_1
            del buf88
            assert_size_stride(arg68_1, (88, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_71], Original ATen: [aten.convolution]
            buf90 = extern_kernels.convolution(buf89, arg68_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=88, bias=None)
            assert_tensor_metadata(buf90, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del arg68_1
            assert_size_stride_grouped((arg69_1, arg70_1, arg71_1), ((88, ), (88, ), (88, )), ((1, ), (1, ), (1, )), 'input')
            buf94 = reinterpret_tensor(buf90, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [x_71, x_72, x_73], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_27.run(buf94, arg69_1, arg70_1, arg71_1, 256, 88, stream=raw_stream0)
            del arg69_1
            del arg70_1
            del arg71_1
            assert_size_stride(arg72_1, (352, 88), (88, 1), 'input')
            buf95 = reinterpret_tensor(buf87, (256, 352), (352, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [x_71, x_72, x_73, x_74], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf94, (256, 88), (88, 1), 0), reinterpret_tensor(arg72_1, (88, 352), (1, 88), 0), out=buf95)
            del arg72_1
            assert_size_stride(arg73_1, (352, ), (1, ), 'input')
            buf96 = reinterpret_tensor(buf95, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf96, arg73_1, 90112, stream=raw_stream0)
            del arg73_1
            assert_size_stride(arg74_1, (88, 352), (352, 1), 'input')
            buf97 = reinterpret_tensor(buf94, (256, 88), (88, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [x_74, x_75, x_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf96, (256, 352), (352, 1), 0), reinterpret_tensor(arg74_1, (352, 88), (1, 352), 0), out=buf97)
            del arg74_1
            assert_size_stride_grouped((arg76_1, arg75_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf98 = buf89; del buf89  # reuse
            # Topologically Sorted Source Nodes: [x_77, x_79, x_80, x_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_29.run(buf98, arg76_1, arg75_1, buf97, 22528, stream=raw_stream0)
            del arg75_1
            del arg76_1
            del buf97
            assert_size_stride(arg77_1, (88, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_82], Original ATen: [aten.convolution]
            buf99 = extern_kernels.convolution(buf98, arg77_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=88, bias=None)
            assert_tensor_metadata(buf99, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del arg77_1
            assert_size_stride_grouped((arg78_1, arg79_1, arg80_1), ((88, ), (88, ), (88, )), ((1, ), (1, ), (1, )), 'input')
            buf103 = reinterpret_tensor(buf99, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [x_82, x_83, x_84], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_27.run(buf103, arg78_1, arg79_1, arg80_1, 256, 88, stream=raw_stream0)
            del arg78_1
            del arg79_1
            del arg80_1
            assert_size_stride(arg81_1, (352, 88), (88, 1), 'input')
            buf104 = reinterpret_tensor(buf96, (256, 352), (352, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [x_82, x_83, x_84, x_85], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf103, (256, 88), (88, 1), 0), reinterpret_tensor(arg81_1, (88, 352), (1, 88), 0), out=buf104)
            del arg81_1
            assert_size_stride(arg82_1, (352, ), (1, ), 'input')
            buf105 = reinterpret_tensor(buf104, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf104  # reuse
            # Topologically Sorted Source Nodes: [x_85, x_86], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf105, arg82_1, 90112, stream=raw_stream0)
            del arg82_1
            assert_size_stride(arg83_1, (88, 352), (352, 1), 'input')
            buf106 = reinterpret_tensor(buf103, (256, 88), (88, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [x_85, x_86, x_88], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf105, (256, 352), (352, 1), 0), reinterpret_tensor(arg83_1, (352, 88), (1, 352), 0), out=buf106)
            del arg83_1
            assert_size_stride_grouped((arg85_1, arg84_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf107 = buf98; del buf98  # reuse
            # Topologically Sorted Source Nodes: [x_88, x_90, x_91, x_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_29.run(buf107, arg85_1, arg84_1, buf106, 22528, stream=raw_stream0)
            del arg84_1
            del arg85_1
            assert_size_stride(arg86_1, (88, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_93], Original ATen: [aten.convolution]
            buf108 = extern_kernels.convolution(buf107, arg86_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=88, bias=None)
            assert_tensor_metadata(buf108, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del arg86_1
            assert_size_stride_grouped((arg87_1, arg88_1, arg89_1), ((88, ), (88, ), (88, )), ((1, ), (1, ), (1, )), 'input')
            buf112 = reinterpret_tensor(buf108, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf108  # reuse
            # Topologically Sorted Source Nodes: [x_93, x_94, x_95], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_27.run(buf112, arg87_1, arg88_1, arg89_1, 256, 88, stream=raw_stream0)
            del arg87_1
            del arg88_1
            del arg89_1
            assert_size_stride(arg90_1, (352, 88), (88, 1), 'input')
            buf113 = reinterpret_tensor(buf105, (256, 352), (352, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [x_93, x_94, x_95, x_96], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf112, (256, 88), (88, 1), 0), reinterpret_tensor(arg90_1, (88, 352), (1, 88), 0), out=buf113)
            del arg90_1
            assert_size_stride(arg91_1, (352, ), (1, ), 'input')
            buf114 = reinterpret_tensor(buf113, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [x_96, x_97], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf114, arg91_1, 90112, stream=raw_stream0)
            del arg91_1
            assert_size_stride(arg92_1, (88, 352), (352, 1), 'input')
            buf115 = reinterpret_tensor(buf112, (256, 88), (88, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [x_96, x_97, x_99], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf114, (256, 352), (352, 1), 0), reinterpret_tensor(arg92_1, (352, 88), (1, 352), 0), out=buf115)
            del arg92_1
            assert_size_stride_grouped((arg94_1, arg93_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf116 = buf107; del buf107  # reuse
            # Topologically Sorted Source Nodes: [x_99, x_101, x_102, x_103], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_29.run(buf116, arg94_1, arg93_1, buf115, 22528, stream=raw_stream0)
            del arg93_1
            del arg94_1
            assert_size_stride(arg95_1, (88, 1, 7, 7), (49, 49, 7, 1), 'input')
            # Topologically Sorted Source Nodes: [x_104], Original ATen: [aten.convolution]
            buf117 = extern_kernels.convolution(buf116, arg95_1, stride=(1, 1), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=88, bias=None)
            assert_tensor_metadata(buf117, (1, 88, 16, 16), (22528, 1, 1408, 88), torch.float32, 'torch.ops.aten.convolution.default')
            del arg95_1
            assert_size_stride_grouped((arg96_1, arg97_1, arg98_1), ((88, ), (88, ), (88, )), ((1, ), (1, ), (1, )), 'input')
            buf121 = reinterpret_tensor(buf117, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [x_104, x_105, x_106], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_27.run(buf121, arg96_1, arg97_1, arg98_1, 256, 88, stream=raw_stream0)
            del arg96_1
            del arg97_1
            del arg98_1
            assert_size_stride(arg99_1, (352, 88), (88, 1), 'input')
            buf122 = reinterpret_tensor(buf114, (256, 352), (352, 1), 0); del buf114  # reuse
            # Topologically Sorted Source Nodes: [x_104, x_105, x_106, x_107], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf121, (256, 88), (88, 1), 0), reinterpret_tensor(arg99_1, (88, 352), (1, 88), 0), out=buf122)
            del arg99_1
            assert_size_stride(arg100_1, (352, ), (1, ), 'input')
            buf123 = reinterpret_tensor(buf122, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [x_107, x_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf123, arg100_1, 90112, stream=raw_stream0)
            del arg100_1
            assert_size_stride(arg101_1, (88, 352), (352, 1), 'input')
            buf124 = reinterpret_tensor(buf121, (256, 88), (88, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [x_107, x_108, x_110], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf123, (256, 352), (352, 1), 0), reinterpret_tensor(arg101_1, (352, 88), (1, 352), 0), out=buf124)
            del arg101_1
            assert_size_stride_grouped((arg103_1, arg102_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf125 = buf116; del buf116  # reuse
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_29.run(buf125, arg103_1, arg102_1, buf124, 22528, stream=raw_stream0)
            del arg102_1
            del arg103_1
            assert_size_stride(arg104_1, (30, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf126 = extern_kernels.convolution(reinterpret_tensor(buf125, (1, 30, 16, 16), (0, 1, 1408, 88), 0), arg104_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=30, bias=None)
            assert_tensor_metadata(buf126, (1, 30, 16, 16), (7680, 256, 16, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg104_1
            assert_size_stride(arg105_1, (30, ), (1, ), 'input')
            buf127 = empty_strided_cuda((1, 30, 16, 16), (7680, 1, 480, 30), torch.float32)
            buf132 = reinterpret_tensor(buf124, (1, 88, 16, 16), (22528, 1, 1408, 88), 0); del buf124  # reuse
            buf129 = reinterpret_tensor(buf132, (1, 30, 16, 16), (22528, 1, 1408, 88), 0)  # alias
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_30.run(buf126, arg105_1, buf125, buf127, buf129, 30, 256, stream=raw_stream0)
            del arg105_1
            del buf126
            assert_size_stride(arg106_1, (30, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4, sp_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf128 = extern_kernels.convolution(buf127, arg106_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=30, bias=None)
            assert_tensor_metadata(buf128, (1, 30, 16, 16), (7680, 1, 480, 30), torch.float32, 'torch.ops.aten.convolution.default')
            del arg106_1
            del buf127
            assert_size_stride(arg107_1, (30, ), (1, ), 'input')
            buf130 = reinterpret_tensor(buf132, (1, 30, 16, 16), (22528, 1, 1408, 88), 30)  # alias
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4, sp_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_31.run(buf128, arg107_1, buf130, 7680, stream=raw_stream0)
            del arg107_1
            del buf128
            buf131 = reinterpret_tensor(buf132, (1, 28, 16, 16), (22528, 1, 1408, 88), 60)  # alias
            # Topologically Sorted Source Nodes: [x_110, x_112, x_113, x_114, chunk_1, sp_3, sp_4, sp_5, x_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_32.run(buf125, buf131, 7168, stream=raw_stream0)
            assert_size_stride_grouped((arg109_1, arg110_1), ((88, ), (88, )), ((1, ), (1, )), 'input')
            buf136 = reinterpret_tensor(buf115, (1, 256, 88), (22528, 88, 1), 0); del buf115  # reuse
            # Topologically Sorted Source Nodes: [reshape_5, x_116, layer_norm_13], Original ATen: [aten.view, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_permute_view_33.run(buf132, arg109_1, arg110_1, buf136, 256, 88, stream=raw_stream0)
            del arg109_1
            del arg110_1
            del buf129
            del buf130
            del buf131
            assert_size_stride_grouped((arg112_1, arg111_1), ((264, ), (264, 88)), ((1, ), (88, 1)), 'input')
            buf137 = empty_strided_cuda((256, 264), (264, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_5, x_116, layer_norm_13, linear_20], Original ATen: [aten.view, aten.permute, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg112_1, reinterpret_tensor(buf136, (256, 88), (88, 1), 0), reinterpret_tensor(arg111_1, (88, 264), (1, 88), 0), alpha=1, beta=1, out=buf137)
            del arg111_1
            del arg112_1
            buf138 = empty_strided_cuda((1, 4, 22, 1, 2), (176, 22, 1, 176, 88), torch.float32)
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_34.run(buf137, buf138, 176, 128, stream=raw_stream0)
            buf139 = empty_strided_cuda((1, 4, 22, 1), (88, 22, 1, 88), torch.float32)
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35.run(buf138, buf139, 88, 2, stream=raw_stream0)
            buf140 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_36.run(buf137, buf140, 176, 128, stream=raw_stream0)
            buf141 = empty_strided_cuda((1, 4, 22, 1), (88, 22, 1, 88), torch.float32)
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_linalg_vector_norm_permute_unbind_view_35.run(buf140, buf141, 88, 2, stream=raw_stream0)
            del buf140
            buf142 = reinterpret_tensor(buf136, (1, 4, 22, 256), (22528, 5632, 256, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_37.run(buf137, buf139, buf142, 88, 256, stream=raw_stream0)
            del buf139
            buf143 = reinterpret_tensor(buf106, (1, 4, 22, 256), (22528, 5632, 256, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_3], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_38.run(buf137, buf141, buf143, 88, 256, stream=raw_stream0)
            del buf141
            buf144 = empty_strided_cuda((4, 22, 22), (484, 22, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, normalize_2, matmul_2, normalize_3, transpose_1], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf142, (4, 22, 256), (5632, 256, 1), 0), reinterpret_tensor(buf143, (4, 256, 22), (5632, 1, 256), 0), out=buf144)
            assert_size_stride(arg113_1, (4, 1, 1), (1, 1, 1), 'input')
            buf148 = reinterpret_tensor(buf144, (1, 4, 22, 22), (1952, 484, 22, 1), 0); del buf144  # reuse
            buf150 = reinterpret_tensor(buf148, (1, 4, 22, 22), (1936, 484, 22, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, attn_4], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_39.run(buf150, arg113_1, 88, 22, stream=raw_stream0)
            del arg113_1
            buf151 = reinterpret_tensor(buf143, (4, 22, 256), (5632, 256, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [linear_20, reshape_6, qkv_1, unbind_1, attn_4, x_117], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf150, (4, 22, 22), (484, 22, 1), 0), reinterpret_tensor(buf137, (4, 22, 256), (22, 1, 264), 176), out=buf151)
            del buf137
            del buf150
            assert_size_stride(arg114_1, (88, 88), (88, 1), 'input')
            buf152 = reinterpret_tensor(buf142, (256, 88), (88, 1), 0); del buf142  # reuse
            # Topologically Sorted Source Nodes: [x_117, permute_30, x_118, x_119], Original ATen: [aten.view, aten.permute, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf151, (256, 88), (1, 256), 0), reinterpret_tensor(arg114_1, (88, 88), (1, 88), 0), out=buf152)
            del arg114_1
            del buf151
            assert_size_stride_grouped((arg108_1, arg115_1, arg116_1, arg117_1), ((88, ), (88, ), (88, ), (88, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf156 = reinterpret_tensor(buf152, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [reshape_5, x_116, x_119, mul_15, x_121, x_122, x_123], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_40.run(buf156, buf132, arg108_1, arg115_1, arg116_1, arg117_1, 256, 88, stream=raw_stream0)
            del arg108_1
            del arg115_1
            del arg116_1
            del arg117_1
            del buf132
            assert_size_stride(arg118_1, (352, 88), (88, 1), 'input')
            buf157 = reinterpret_tensor(buf123, (256, 352), (352, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [reshape_5, x_116, x_119, mul_15, x_121, x_122, x_123, x_124], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf156, (256, 88), (88, 1), 0), reinterpret_tensor(arg118_1, (88, 352), (1, 88), 0), out=buf157)
            del arg118_1
            assert_size_stride(arg119_1, (352, ), (1, ), 'input')
            buf158 = reinterpret_tensor(buf157, (1, 16, 16, 352), (90112, 5632, 352, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [x_124, x_125], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_28.run(buf158, arg119_1, 90112, stream=raw_stream0)
            del arg119_1
            assert_size_stride(arg120_1, (88, 352), (352, 1), 'input')
            buf159 = reinterpret_tensor(buf156, (256, 88), (88, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [x_124, x_125, x_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf158, (256, 352), (352, 1), 0), reinterpret_tensor(arg120_1, (352, 88), (1, 352), 0), out=buf159)
            del arg120_1
            del buf158
            assert_size_stride_grouped((arg122_1, arg121_1, arg123_1, arg124_1), ((88, ), (88, ), (88, ), (88, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf163 = reinterpret_tensor(buf125, (1, 16, 16, 88), (22528, 1408, 88, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mul_native_layer_norm_permute_41.run(buf163, arg122_1, arg121_1, buf159, arg123_1, arg124_1, 256, 88, stream=raw_stream0)
            del arg121_1
            del arg122_1
            del arg123_1
            del arg124_1
            del buf159
            assert_size_stride(arg125_1, (168, 88, 2, 2), (352, 4, 2, 1), 'input')
            buf164 = empty_strided_cuda((168, 88, 2, 2), (352, 1, 176, 88), torch.float32)
            # Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133, x_134, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_42.run(arg125_1, buf164, 14784, 4, stream=raw_stream0)
            del arg125_1
            # Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133, x_134, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            buf165 = extern_kernels.convolution(reinterpret_tensor(buf163, (1, 88, 16, 16), (0, 1, 1408, 88), 0), buf164, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf165, (1, 168, 8, 8), (10752, 1, 1344, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del buf163
            del buf164
            assert_size_stride(arg126_1, (168, ), (1, ), 'input')
            buf166 = buf165; del buf165  # reuse
            # Topologically Sorted Source Nodes: [x_127, x_129, x_130, x_131, x_132, x_133, x_134, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.native_layer_norm, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_native_layer_norm_permute_43.run(buf166, arg126_1, 10752, stream=raw_stream0)
            del arg126_1
            assert_size_stride(arg127_1, (168, 1, 9, 9), (81, 81, 9, 1), 'input')
            # Topologically Sorted Source Nodes: [x_135], Original ATen: [aten.convolution]
            buf167 = extern_kernels.convolution(buf166, arg127_1, stride=(1, 1), padding=(4, 4), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=168, bias=None)
            assert_tensor_metadata(buf167, (1, 168, 8, 8), (10752, 1, 1344, 168), torch.float32, 'torch.ops.aten.convolution.default')
            del arg127_1
            assert_size_stride_grouped((arg128_1, arg129_1, arg130_1), ((168, ), (168, ), (168, )), ((1, ), (1, ), (1, )), 'input')
            buf171 = reinterpret_tensor(buf167, (1, 8, 8, 168), (10752, 1344, 168, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [x_135, x_136, x_137], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_44.run(buf171, arg128_1, arg129_1, arg130_1, 64, 168, stream=raw_stream0)
            del arg128_1
            del arg129_1
            del arg130_1
            assert_size_stride(arg131_1, (672, 168), (168, 1), 'input')
            buf172 = empty_strided_cuda((64, 672), (672, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_135, x_136, x_137, x_138], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf171, (64, 168), (168, 1), 0), reinterpret_tensor(arg131_1, (168, 672), (1, 168), 0), out=buf172)
            del arg131_1
            assert_size_stride(arg132_1, (672, ), (1, ), 'input')
            buf173 = reinterpret_tensor(buf172, (1, 8, 8, 672), (43008, 5376, 672, 1), 0); del buf172  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_45.run(buf173, arg132_1, 43008, stream=raw_stream0)
            del arg132_1
            assert_size_stride(arg133_1, (168, 672), (672, 1), 'input')
            buf174 = reinterpret_tensor(buf171, (64, 168), (168, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [x_138, x_139, x_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf173, (64, 672), (672, 1), 0), reinterpret_tensor(arg133_1, (672, 168), (1, 672), 0), out=buf174)
            del arg133_1
            assert_size_stride_grouped((arg135_1, arg134_1), ((168, ), (168, )), ((1, ), (1, )), 'input')
            buf175 = buf166; del buf166  # reuse
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_mul_permute_46.run(buf175, arg135_1, arg134_1, buf174, 10752, stream=raw_stream0)
            del arg134_1
            del arg135_1
            assert_size_stride(arg136_1, (42, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf176 = extern_kernels.convolution(reinterpret_tensor(buf175, (1, 42, 8, 8), (0, 1, 1344, 168), 0), arg136_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=42, bias=None)
            assert_tensor_metadata(buf176, (1, 42, 8, 8), (2688, 64, 8, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg136_1
            assert_size_stride(arg137_1, (42, ), (1, ), 'input')
            buf177 = empty_strided_cuda((1, 42, 8, 8), (2688, 1, 336, 42), torch.float32)
            buf185 = reinterpret_tensor(buf174, (1, 168, 8, 8), (10752, 1, 1344, 168), 0); del buf174  # reuse
            buf181 = reinterpret_tensor(buf185, (1, 42, 8, 8), (10752, 1, 1344, 168), 0)  # alias
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_47.run(buf176, arg137_1, buf175, buf177, buf181, 42, 64, stream=raw_stream0)
            del arg137_1
            del buf176
            assert_size_stride(arg138_1, (42, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf178 = extern_kernels.convolution(buf177, arg138_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=42, bias=None)
            assert_tensor_metadata(buf178, (1, 42, 8, 8), (2688, 1, 336, 42), torch.float32, 'torch.ops.aten.convolution.default')
            del arg138_1
            assert_size_stride(arg139_1, (42, ), (1, ), 'input')
            buf179 = buf177; del buf177  # reuse
            buf182 = reinterpret_tensor(buf185, (1, 42, 8, 8), (10752, 1, 1344, 168), 42)  # alias
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_48.run(buf178, arg139_1, buf175, buf179, buf182, 2688, stream=raw_stream0)
            del arg139_1
            del buf178
            assert_size_stride(arg140_1, (42, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10, sp_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            buf180 = extern_kernels.convolution(buf179, arg140_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=42, bias=None)
            assert_tensor_metadata(buf180, (1, 42, 8, 8), (2688, 1, 336, 42), torch.float32, 'torch.ops.aten.convolution.default')
            del arg140_1
            del buf179
            assert_size_stride(arg141_1, (42, ), (1, ), 'input')
            buf183 = reinterpret_tensor(buf185, (1, 42, 8, 8), (10752, 1, 1344, 168), 84)  # alias
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10, sp_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_convolution_mul_permute_split_49.run(buf180, arg141_1, buf183, 2688, stream=raw_stream0)
            del arg141_1
            del buf180
            buf184 = reinterpret_tensor(buf185, (1, 42, 8, 8), (10752, 1, 1344, 168), 126)  # alias
            # Topologically Sorted Source Nodes: [x_141, x_143, x_144, x_145, chunk_2, sp_7, sp_8, sp_9, sp_10, sp_11, x_146], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.split, aten.convolution, aten.cat]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_cat_convolution_mul_permute_split_50.run(buf175, buf184, 2688, stream=raw_stream0)
            assert_size_stride_grouped((arg143_1, arg144_1), ((168, ), (168, )), ((1, ), (1, )), 'input')
            buf189 = empty_strided_cuda((1, 64, 168), (10752, 168, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_147, layer_norm_17], Original ATen: [aten.view, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_native_layer_norm_permute_view_51.run(buf185, arg143_1, arg144_1, buf189, 64, 168, stream=raw_stream0)
            del arg143_1
            del arg144_1
            del buf181
            del buf182
            del buf183
            del buf184
            assert_size_stride_grouped((arg146_1, arg145_1), ((504, ), (504, 168)), ((1, ), (168, 1)), 'input')
            buf190 = empty_strided_cuda((64, 504), (504, 1), torch.float32)
            # Topologically Sorted Source Nodes: [reshape_9, x_147, layer_norm_17, linear_26], Original ATen: [aten.view, aten.permute, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg146_1, reinterpret_tensor(buf189, (64, 168), (168, 1), 0), reinterpret_tensor(arg145_1, (168, 504), (1, 168), 0), alpha=1, beta=1, out=buf190)
            del arg145_1
            del arg146_1
            buf193 = reinterpret_tensor(buf189, (1, 4, 42, 64), (10752, 2688, 64, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, normalize_4], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_52.run(buf190, buf193, 168, 64, stream=raw_stream0)
            buf194 = empty_strided_cuda((1, 4, 42, 64), (10752, 2688, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, normalize_5], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clamp_min_div_expand_linalg_vector_norm_permute_unbind_view_53.run(buf190, buf194, 168, 64, stream=raw_stream0)
            buf195 = empty_strided_cuda((4, 42, 42), (1764, 42, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, normalize_4, matmul_4, normalize_5, transpose_2], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten.linalg_vector_norm, aten.clamp_min, aten.expand, aten.div, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf193, (4, 42, 64), (2688, 64, 1), 0), reinterpret_tensor(buf194, (4, 64, 42), (2688, 1, 64), 0), out=buf195)
            assert_size_stride(arg147_1, (4, 1, 1), (1, 1, 1), 'input')
            buf199 = empty_strided_cuda((1, 4, 42, 42), (7168, 1792, 42, 1), torch.float32)
            buf201 = buf199; del buf199  # reuse
            # Topologically Sorted Source Nodes: [matmul_4, attn_7], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.ge, aten.scalar_tensor, aten.neg, aten.where, aten.amax, aten.sub, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_abs_all_amax_eq_ge_mul_ne_neg_scalar_tensor_sub_view_where_54.run(buf201, buf195, arg147_1, 168, 42, stream=raw_stream0)
            del arg147_1
            del buf195
            buf202 = reinterpret_tensor(buf194, (4, 42, 64), (2688, 64, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [linear_26, reshape_10, qkv_2, unbind_2, attn_7, x_148], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._softmax, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf201, (4, 42, 42), (1792, 42, 1), 0), reinterpret_tensor(buf190, (4, 42, 64), (42, 1, 504), 336), out=buf202)
            del buf190
            del buf201
            assert_size_stride(arg148_1, (168, 168), (168, 1), 'input')
            buf203 = reinterpret_tensor(buf193, (64, 168), (168, 1), 0); del buf193  # reuse
            # Topologically Sorted Source Nodes: [x_148, permute_38, x_149, x_150], Original ATen: [aten.view, aten.permute, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf202, (64, 168), (1, 64), 0), reinterpret_tensor(arg148_1, (168, 168), (1, 168), 0), out=buf203)
            del arg148_1
            del buf202
            assert_size_stride_grouped((arg142_1, arg149_1, arg150_1, arg151_1), ((168, ), (168, ), (168, ), (168, )), ((1, ), (1, ), (1, ), (1, )), 'input')
            buf207 = reinterpret_tensor(buf203, (1, 8, 8, 168), (10752, 1344, 168, 1), 0); del buf203  # reuse
            # Topologically Sorted Source Nodes: [reshape_9, x_147, x_150, mul_19, x_152, x_153, x_154], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mul_native_layer_norm_permute_view_55.run(buf207, buf185, arg142_1, arg149_1, arg150_1, arg151_1, 64, 168, stream=raw_stream0)
            del arg142_1
            del arg149_1
            del arg150_1
            del arg151_1
            del buf185
            assert_size_stride(arg152_1, (672, 168), (168, 1), 'input')
            buf208 = reinterpret_tensor(buf173, (64, 672), (672, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [reshape_9, x_147, x_150, mul_19, x_152, x_153, x_154, x_155], Original ATen: [aten.view, aten.permute, aten._unsafe_view, aten.add, aten.mul, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf207, (64, 168), (168, 1), 0), reinterpret_tensor(arg152_1, (168, 672), (1, 168), 0), out=buf208)
            del arg152_1
            assert_size_stride(arg153_1, (672, ), (1, ), 'input')
            buf209 = reinterpret_tensor(buf208, (1, 8, 8, 672), (43008, 5376, 672, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [x_155, x_156], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_45.run(buf209, arg153_1, 43008, stream=raw_stream0)
            del arg153_1
            assert_size_stride(arg154_1, (168, 672), (672, 1), 'input')
            buf210 = reinterpret_tensor(buf207, (64, 168), (168, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [x_155, x_156, x_158], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf209, (64, 672), (672, 1), 0), reinterpret_tensor(arg154_1, (672, 168), (1, 672), 0), out=buf210)
            del arg154_1
            del buf209
            assert_size_stride_grouped((arg156_1, arg155_1), ((168, ), (168, )), ((1, ), (1, )), 'input')
            buf211 = empty_strided_cuda((1, 168, 1, 1), (168, 1, 168, 168), torch.float32)
            buf212 = reinterpret_tensor(buf211, (1, 168, 1, 1), (168, 1, 1, 1), 0); del buf211  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_160, x_161, x_162, x_163], Original ATen: [aten.addmm, aten._unsafe_view, aten.mul, aten.permute, aten.add, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_mean_mul_permute_56.run(buf212, buf175, arg156_1, arg155_1, buf210, 168, 64, stream=raw_stream0)
            del arg155_1
            del arg156_1
            del buf175
            del buf210
            assert_size_stride_grouped((arg157_1, arg158_1), ((168, ), (168, )), ((1, ), (1, )), 'input')
            buf216 = reinterpret_tensor(buf212, (1, 1, 1, 168), (168, 1, 168, 1), 0); del buf212  # reuse
            # Topologically Sorted Source Nodes: [x_163, x_164, x_165], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_as_strided_native_layer_norm_permute_57.run(buf216, arg157_1, arg158_1, 1, 168, stream=raw_stream0)
            del arg157_1
            del arg158_1
            assert_size_stride_grouped((arg160_1, arg159_1), ((1000, ), (1000, 168)), ((1, ), (168, 1)), 'input')
            buf217 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_163, x_164, x_165, x_166, x_167, x_169], Original ATen: [aten.as_strided, aten.permute, aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg160_1, reinterpret_tensor(buf216, (1, 168), (0, 1), 0), reinterpret_tensor(arg159_1, (168, 1000), (1, 168), 0), alpha=1, beta=1, out=buf217)
            del arg159_1
            del arg160_1
            del buf216
        return (buf217, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((24, 3, 4, 4), (48, 16, 4, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 256, 256), (196608, 65536, 256, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((24, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((96, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((24, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((24, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((96, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((24, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((48, 24, 2, 2), (96, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((48, 1, 5, 5), (25, 25, 5, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((192, 48), (48, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((48, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((24, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((24, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((48, 64, 1, 1), (64, 1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((144, 48), (48, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((144, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((4, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((48, 48), (48, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((192, 48), (48, 1), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((48, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((48, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((88, 48, 2, 2), (192, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((88, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((88, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((88, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((88, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((88, 1, 7, 7), (49, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((30, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((30, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((30, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((30, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((264, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((264, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((4, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((88, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((352, 88), (88, 1), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((352, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((88, 352), (352, 1), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((88, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((168, 88, 2, 2), (352, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((168, 1, 9, 9), (81, 81, 9, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((672, 168), (168, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((168, 672), (672, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((42, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((42, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((42, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((42, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((42, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((42, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((504, 168), (168, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((504, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((4, 1, 1), (1, 1, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((168, 168), (168, 1), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((672, 168), (168, 1), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((672, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((168, 672), (672, 1), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((168, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((1000, 168), (168, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

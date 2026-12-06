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


# kernel path: /workspace/work/survey/cache/j6/cj66tktkldrhtvpmo7ywmp2irzdxtpij3p5d7p4rs2afvfnohtyx.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg2_1 : Tensor "f32[1, 3, 224, 224][150528, 50176, 224, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %convolution : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/fv/cfvszrwb3jwkt7rtd2g7vnnz5xx4kfhzblsgjvul2picwjjlkcc5.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[32, 3, 7, 7][147, 49, 7, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 128, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 37632, 'x': 18816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 96
    xnumel = 49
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
    tmp0 = tl.load(in_ptr0 + (x2 + 49*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 147*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ij/cijkwuq2xw7as4wwxffd2gxgtl2vhwu4xigfjpno5nyx2t2cws6v.py
# Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view]
# Source node to ATen node mapping:
#   x => convolution
#   x_1 => permute
#   x_2 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_3 => view
#   x_4 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %buf2 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf4]
#   %arg3_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_3 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf8 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=buf8]
#   %arg5_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %convolution : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 32][100352, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %view : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1, -1, 32]), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg5_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg6_1), kwargs = {})
#   return %getitem_1,%buf4,%add_1,%getitem_3,%buf8,%add_3
triton_per_fused_convolution_native_layer_norm_permute_view_2 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_view_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_view_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 8, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2409088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_view_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 32, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 32.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])
    tmp31 = tl.where(xmask, tmp29, 0)
    tmp32 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = (tmp35 / tmp10)
    tmp37 = tmp29 - tmp36
    tmp38 = tmp37 * tmp37
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
    tmp41 = tl.where(xmask, tmp39, 0)
    tmp42 = tl.sum(tmp41, 1)[:, None].to(tl.float32)
    tmp43 = tmp28 - tmp36
    tmp44 = (tmp42 / tmp19)
    tmp45 = tl.full([1, 1], 1e-06, tl.float32)
    tmp46 = tmp44 + tmp45
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp43 * tmp47
    tmp50 = tmp48 * tmp49
    tmp52 = tmp50 + tmp51
    tl.store(in_out_ptr0 + (r0_1 + 32*x0), tmp28, xmask)
    tl.store(out_ptr4 + (r0_1 + 32*x0), tmp52, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/j6/cj6bnjxgj6pqvhcmiflnnb4lq6yce4a6jufwch6a5mivejvyed3y.py
# Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1], Original ATen: [aten.permute, aten.view, aten.convolution]
# Source node to ATen node mapping:
#   conv2d_1 => convolution_1
#   permute_2 => permute_3
#   x_5 => view_4
# Graph fragment:
#   %arg9_1 : Tensor "f32[32, 32, 8, 8][2048, 64, 8, 1]cuda:0" = PlaceHolder[target=arg9_1]
#   %permute_3 : Tensor "f32[1, 32, 3136][100352, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 2, 1]), kwargs = {})
#   %view_4 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_3, [1, 32, 56, 56]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 32, 7, 7][1568, 1, 224, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_4, %arg9_1, %arg10_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf11
triton_poi_fused_convolution_permute_view_3 = async_compile.triton('triton_poi_fused_convolution_permute_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 64}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_permute_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_permute_view_3(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 64
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 32)
    y1 = yindex // 32
    tmp0 = tl.load(in_ptr0 + (x2 + 64*y3), xmask)
    tl.store(out_ptr0 + (y0 + 32*x2 + 2048*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/s4/cs43ieuczilkfvo6agg7ooisd32wugpyxhsf6bnjuyaqpa5msj2w.py
# Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1, reshape_3, x_6, x_7], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
# Source node to ATen node mapping:
#   conv2d_1 => convolution_1
#   permute_2 => permute_3
#   reshape_3 => view_5
#   x_5 => view_4
#   x_6 => permute_4
#   x_7 => add_4, add_5, mul_4, mul_5, rsqrt_2, sub_2, var_mean_2
# Graph fragment:
#   %buf12 : Tensor "f32[1, 32, 7, 7][1568, 1, 224, 32]cuda:0" = PlaceHolder[target=buf12]
#   %arg10_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %getitem_5 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf14 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf14]
#   %arg11_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg12_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %permute_3 : Tensor "f32[1, 32, 3136][100352, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_3, [0, 2, 1]), kwargs = {})
#   %view_4 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_3, [1, 32, 56, 56]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 32, 7, 7][1568, 1, 224, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_4, %arg9_1, %arg10_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_5 : Tensor "f32[1, 32, 49][1568, 1, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_1, [1, 32, 49]), kwargs = {})
#   %permute_4 : Tensor "f32[1, 49, 32][1568, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [0, 2, 1]), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_4, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 49, 32][1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_4, %getitem_5), kwargs = {})
#   %add_4 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_4 : Tensor "f32[1, 49, 32][1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_5 : Tensor "f32[1, 49, 32][1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %arg11_1), kwargs = {})
#   %add_5 : Tensor "f32[1, 49, 32][1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %arg12_1), kwargs = {})
#   return %getitem_5,%buf14,%add_5
triton_per_fused_convolution_native_layer_norm_permute_view_4 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 32},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_view_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 19200}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_view_4(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 32, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 32.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 32*x0), tmp28, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qm/cqmnaczzpzw6ghamde5n2ehlnree6xgntxcjnmc4kew3sv2nrp7q.py
# Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_10, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   x => convolution
#   x_1 => permute
#   x_10 => add_tensor_15, view_11
#   x_12 => add_6
#   x_13 => add_7, add_8, mul_6, mul_7, rsqrt_3, sub_3, var_mean_3
#   x_2 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_3 => view
# Graph fragment:
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0" = PlaceHolder[target=add_1]
#   %arg16_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_15 : Tensor "f32[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %getitem_13 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf26 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=buf26]
#   %arg17_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %convolution : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 32][100352, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %view : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1, -1, 32]), kwargs = {})
#   %add_tensor_15 : Tensor "f32[3136, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_15), kwargs = {})
#   %view_11 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [1, 3136, 32]), kwargs = {})
#   %add_6 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %view_11), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_6, %getitem_13), kwargs = {})
#   %add_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_6 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %arg17_1), kwargs = {})
#   %add_8 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %arg18_1), kwargs = {})
#   return %getitem_13,%buf26,%add_8
triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1606016}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 32, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 32.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 32*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y3/cy35vrcuc2dslwoubylregg2p6ynohv3fnefcsb7uru76nepavft.py
# Topologically Sorted Source Nodes: [x_14, transpose_1, x_15, x_16, flatten, x_17, x_18], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
# Source node to ATen node mapping:
#   flatten => view_15
#   transpose_1 => permute_10
#   x_14 => view_13
#   x_15 => view_14
#   x_16 => convolution_2
#   x_17 => permute_11
#   x_18 => add_9, erf, mul_10, mul_8, mul_9
# Graph fragment:
#   %buf30 : Tensor "f32[1, 256, 56, 56][802816, 3136, 56, 1]cuda:0" = PlaceHolder[target=buf30]
#   %arg22_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %view_13 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_3, [1, 3136, 256]), kwargs = {})
#   %permute_10 : Tensor "f32[1, 256, 3136][802816, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_13, [0, 2, 1]), kwargs = {})
#   %view_14 : Tensor "f32[1, 256, 56, 56][802816, 1, 14336, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_10, [1, 256, 56, 56]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 56, 56][802816, 1, 14336, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_14, %arg21_1, %arg22_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 256), kwargs = {})
#   %view_15 : Tensor "f32[1, 256, 3136][802816, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_2, [1, 256, 3136]), kwargs = {})
#   %permute_11 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 2, 1]), kwargs = {})
#   %mul_8 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_11, 0.5), kwargs = {})
#   %mul_9 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_11, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_9,), kwargs = {})
#   %add_9 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_10 : Tensor "f32[1, 3136, 256][802816, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %add_9), kwargs = {})
#   return %mul_10
triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 4096}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 6422528, 'x': 3212288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 256
    xnumel = 3136
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 3136*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 256*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hq/chqsy2rfusrznxqnpa6hl2pbf64gfcawr7njnapwgyklzpxwvu4r.py
# Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_10, x_12, x_20, x_22, x_23], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   x => convolution
#   x_1 => permute
#   x_10 => add_tensor_15, view_11
#   x_12 => add_6
#   x_2 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   x_20 => add_tensor_14, view_17
#   x_22 => add_10
#   x_23 => add_11, add_12, mul_11, mul_12, rsqrt_4, sub_4, var_mean_4
#   x_3 => view
# Graph fragment:
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0" = PlaceHolder[target=add_1]
#   %arg16_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_15 : Tensor "f32[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_default_15]
#   %arg24_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %mm_default_14 : Tensor "f32[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_default_14]
#   %add_10 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0" = PlaceHolder[target=add_10]
#   %getitem_15 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=getitem_15]
#   %buf35 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=buf35]
#   %arg25_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg25_1]
#   %arg26_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %convolution : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 32][100352, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %view : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [1, -1, 32]), kwargs = {})
#   %add_tensor_15 : Tensor "f32[3136, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_15), kwargs = {})
#   %view_11 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_15, [1, 3136, 32]), kwargs = {})
#   %add_6 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view, %view_11), kwargs = {})
#   %add_tensor_14 : Tensor "f32[3136, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg24_1, %mm_default_14), kwargs = {})
#   %view_17 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_14, [1, 3136, 32]), kwargs = {})
#   %add_10 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %view_17), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_15), kwargs = {})
#   %add_11 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_11 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_12 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, %arg25_1), kwargs = {})
#   %add_12 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %arg26_1), kwargs = {})
#   return %add_10,%getitem_15,%buf35,%add_12
triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_7 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_7', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2810368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 32, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 32.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 32*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 32*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/t7/ct7doitblipysqg5hdlxgxue7vcihr3ndug6rrk6w6ybdj4vr5cp.py
# Topologically Sorted Source Nodes: [x_29, x_31, x_39, x_41, x_42, reshape_11, permute_9, x_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   permute_9 => permute_25
#   reshape_11 => view_35
#   x_29 => add_tensor_13, view_28
#   x_31 => add_15
#   x_39 => add_tensor_12, view_34
#   x_41 => add_19
#   x_42 => add_20, add_21, mul_20, mul_21, rsqrt_7, sub_7, var_mean_7
#   x_43 => clone_1
# Graph fragment:
#   %add_10 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0" = PlaceHolder[target=add_10]
#   %arg36_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %mm_default_13 : Tensor "f32[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_default_13]
#   %arg44_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %mm_default_12 : Tensor "f32[3136, 32][32, 1]cuda:0" = PlaceHolder[target=mm_default_12]
#   %add_19 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0" = PlaceHolder[target=add_19]
#   %getitem_27 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=getitem_27]
#   %buf62 : Tensor "f32[1, 3136, 1][3136, 1, 3136]cuda:0" = PlaceHolder[target=buf62]
#   %arg45_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %add_tensor_13 : Tensor "f32[3136, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg36_1, %mm_default_13), kwargs = {})
#   %view_28 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_13, [1, 3136, 32]), kwargs = {})
#   %add_15 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_28), kwargs = {})
#   %add_tensor_12 : Tensor "f32[3136, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg44_1, %mm_default_12), kwargs = {})
#   %view_34 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_12, [1, 3136, 32]), kwargs = {})
#   %add_19 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_15, %view_34), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_19, %getitem_27), kwargs = {})
#   %add_20 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg46_1), kwargs = {})
#   %view_35 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_21, [1, 56, 56, -1]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_35, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   return %add_19,%getitem_27,%buf62,%clone_1
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_8 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_8', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2007552}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_8(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 3136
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 32*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 32, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 32.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 32*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2i/c2ihy2q2jfum2qqhsdg2fghnazvjowk5gf35pmd7tgdvxvpz5rdi.py
# Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_9 => permute_25
#   reshape_11 => view_35
#   x_42 => add_20, add_21, mul_20, mul_21, rsqrt_7, sub_7, var_mean_7
#   x_43 => clone_1
#   x_44 => convolution_5
# Graph fragment:
#   %arg47_1 : Tensor "f32[64, 32, 3, 3][288, 9, 3, 1]cuda:0" = PlaceHolder[target=arg47_1]
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_19, %getitem_27), kwargs = {})
#   %add_20 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg46_1), kwargs = {})
#   %view_35 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_21, [1, 56, 56, -1]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_35, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_1, %arg47_1, %arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf65
triton_poi_fused_clone_convolution_native_layer_norm_permute_view_9 = async_compile.triton('triton_poi_fused_clone_convolution_native_layer_norm_permute_view_9', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_clone_convolution_native_layer_norm_permute_view_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 147456, 'x': 73728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_convolution_native_layer_norm_permute_view_9(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 2048
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 32)
    y1 = yindex // 32
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 32*x2 + 288*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oc/coc54rgrk63lkvworl6cd5mtmahmrg6hgvfhhekl7eez6us2uvlx.py
# Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_48], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_9 => permute_25
#   reshape_11 => view_35
#   x_42 => add_20, add_21, mul_20, mul_21, rsqrt_7, sub_7, var_mean_7
#   x_43 => clone_1
#   x_44 => convolution_5
#   x_45 => permute_26
#   x_46 => add_22, add_23, clone_2, mul_22, mul_23, rsqrt_8, sub_8, var_mean_8
#   x_47 => view_36
#   x_48 => add_24, add_25, mul_24, mul_25, rsqrt_9, sub_9, var_mean_9
# Graph fragment:
#   %buf66 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0" = PlaceHolder[target=buf66]
#   %arg48_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg48_1]
#   %getitem_29 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_29]
#   %buf68 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf68]
#   %arg49_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %arg50_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0" = PlaceHolder[target=add_23]
#   %getitem_31 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=getitem_31]
#   %buf72 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=buf72]
#   %arg51_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_19, %getitem_27), kwargs = {})
#   %add_20 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg46_1), kwargs = {})
#   %view_35 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_21, [1, 56, 56, -1]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_35, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_1, %arg47_1, %arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_26 : Tensor "f32[1, 28, 28, 64][50176, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_5, [0, 2, 3, 1]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_26,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_2, %getitem_29), kwargs = {})
#   %add_22 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg49_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg50_1), kwargs = {})
#   %view_36 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_23, [1, -1, 64]), kwargs = {})
#   %var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_36, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_9 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_36, %getitem_31), kwargs = {})
#   %add_24 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_30, 1e-06), kwargs = {})
#   %rsqrt_9 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_24,), kwargs = {})
#   %mul_24 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %rsqrt_9), kwargs = {})
#   %mul_25 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %arg51_1), kwargs = {})
#   %add_25 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %arg52_1), kwargs = {})
#   return %getitem_29,%buf68,%add_23,%getitem_31,%buf72,%add_25
triton_per_fused_clone_convolution_native_layer_norm_permute_view_10 = async_compile.triton('triton_per_fused_clone_convolution_native_layer_norm_permute_view_10', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_clone_convolution_native_layer_norm_permute_view_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 8, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1205504}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_clone_convolution_native_layer_norm_permute_view_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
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
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 64.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])
    tmp31 = tl.where(xmask, tmp29, 0)
    tmp32 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = (tmp35 / tmp10)
    tmp37 = tmp29 - tmp36
    tmp38 = tmp37 * tmp37
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
    tmp41 = tl.where(xmask, tmp39, 0)
    tmp42 = tl.sum(tmp41, 1)[:, None].to(tl.float32)
    tmp43 = tmp28 - tmp36
    tmp44 = (tmp42 / tmp19)
    tmp45 = tl.full([1, 1], 1e-06, tl.float32)
    tmp46 = tmp44 + tmp45
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp43 * tmp47
    tmp50 = tmp48 * tmp49
    tmp52 = tmp50 + tmp51
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp28, xmask)
    tl.store(out_ptr4 + (r0_1 + 64*x0), tmp52, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/c6/cc6hr6ao4qsadx375k33hjlf3lpefpv6a3vfeqzdf4w4byrzvy33.py
# Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6], Original ATen: [aten.permute, aten.view, aten.convolution]
# Source node to ATen node mapping:
#   conv2d_6 => convolution_6
#   permute_12 => permute_29
#   x_49 => view_40
# Graph fragment:
#   %arg55_1 : Tensor "f32[64, 64, 4, 4][1024, 16, 4, 1]cuda:0" = PlaceHolder[target=arg55_1]
#   %permute_29 : Tensor "f32[1, 64, 784][50176, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_25, [0, 2, 1]), kwargs = {})
#   %view_40 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_29, [1, 64, 28, 28]), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 64, 7, 7][3136, 1, 448, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_40, %arg55_1, %arg56_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf75
triton_poi_fused_convolution_permute_view_11 = async_compile.triton('triton_poi_fused_convolution_permute_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_permute_view_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 524288, 'x': 262144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_permute_view_11(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 4096
    xnumel = 16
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
    tmp0 = tl.load(in_ptr0 + (x2 + 16*y3), xmask)
    tl.store(out_ptr0 + (y0 + 64*x2 + 1024*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/x5/cx5cz5wscqtv5j4bo5lszknbkpcplbdyxuq5swegbjxpd7qaa5u4.py
# Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6, reshape_15, x_50, x_51], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
# Source node to ATen node mapping:
#   conv2d_6 => convolution_6
#   permute_12 => permute_29
#   reshape_15 => view_41
#   x_49 => view_40
#   x_50 => permute_30
#   x_51 => add_26, add_27, mul_26, mul_27, rsqrt_10, sub_10, var_mean_10
# Graph fragment:
#   %buf76 : Tensor "f32[1, 64, 7, 7][3136, 1, 448, 64]cuda:0" = PlaceHolder[target=buf76]
#   %arg56_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg56_1]
#   %getitem_33 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_33]
#   %buf78 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf78]
#   %arg57_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %arg58_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %permute_29 : Tensor "f32[1, 64, 784][50176, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_25, [0, 2, 1]), kwargs = {})
#   %view_40 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_29, [1, 64, 28, 28]), kwargs = {})
#   %convolution_6 : Tensor "f32[1, 64, 7, 7][3136, 1, 448, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_40, %arg55_1, %arg56_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_41 : Tensor "f32[1, 64, 49][3136, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_6, [1, 64, 49]), kwargs = {})
#   %permute_30 : Tensor "f32[1, 49, 64][3136, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_41, [0, 2, 1]), kwargs = {})
#   %var_mean_10 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_30, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_10 : Tensor "f32[1, 49, 64][3136, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_30, %getitem_33), kwargs = {})
#   %add_26 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_32, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_26,), kwargs = {})
#   %mul_26 : Tensor "f32[1, 49, 64][3136, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_10, %rsqrt_10), kwargs = {})
#   %mul_27 : Tensor "f32[1, 49, 64][3136, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_26, %arg57_1), kwargs = {})
#   %add_27 : Tensor "f32[1, 49, 64][3136, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_27, %arg58_1), kwargs = {})
#   return %getitem_33,%buf78,%add_27
triton_per_fused_convolution_native_layer_norm_permute_view_12 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_view_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 38400}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_view_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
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
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 64.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp28, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ic/cicvrk5gb6huyw3at5wohlt75lzdyhitu32axrp4i5cprjpw3odl.py
# Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_54, x_56, x_57], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_9 => permute_25
#   reshape_11 => view_35
#   x_42 => add_20, add_21, mul_20, mul_21, rsqrt_7, sub_7, var_mean_7
#   x_43 => clone_1
#   x_44 => convolution_5
#   x_45 => permute_26
#   x_46 => add_22, add_23, clone_2, mul_22, mul_23, rsqrt_8, sub_8, var_mean_8
#   x_47 => view_36
#   x_54 => add_tensor_11, view_47
#   x_56 => add_28
#   x_57 => add_29, add_30, mul_28, mul_29, rsqrt_11, sub_11, var_mean_11
# Graph fragment:
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0" = PlaceHolder[target=add_23]
#   %arg62_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %mm_default_11 : Tensor "f32[784, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_11]
#   %getitem_41 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=getitem_41]
#   %buf90 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=buf90]
#   %arg63_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %arg64_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_19, %getitem_27), kwargs = {})
#   %add_20 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg46_1), kwargs = {})
#   %view_35 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_21, [1, 56, 56, -1]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_35, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_1, %arg47_1, %arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_26 : Tensor "f32[1, 28, 28, 64][50176, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_5, [0, 2, 3, 1]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_26,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_2, %getitem_29), kwargs = {})
#   %add_22 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg49_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg50_1), kwargs = {})
#   %view_36 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_23, [1, -1, 64]), kwargs = {})
#   %add_tensor_11 : Tensor "f32[784, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_11), kwargs = {})
#   %view_47 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_11, [1, 784, 64]), kwargs = {})
#   %add_28 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_36, %view_47), kwargs = {})
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_28, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_11 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_28, %getitem_41), kwargs = {})
#   %add_29 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_40, 1e-06), kwargs = {})
#   %rsqrt_11 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_11), kwargs = {})
#   %mul_29 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %arg63_1), kwargs = {})
#   %add_30 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %arg64_1), kwargs = {})
#   return %getitem_41,%buf90,%add_30
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 803584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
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
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 64*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ff/cffgk3tcgxiji6lxrxm7jcxjm4aqdidjfleqvwgmyqoa4xxxukt5.py
# Topologically Sorted Source Nodes: [x_58, transpose_7, x_59, x_60, flatten_2, x_61, x_62], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
# Source node to ATen node mapping:
#   flatten_2 => view_51
#   transpose_7 => permute_36
#   x_58 => view_49
#   x_59 => view_50
#   x_60 => convolution_7
#   x_61 => permute_37
#   x_62 => add_31, erf_2, mul_30, mul_31, mul_32
# Graph fragment:
#   %buf94 : Tensor "f32[1, 512, 28, 28][401408, 784, 28, 1]cuda:0" = PlaceHolder[target=buf94]
#   %arg68_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %view_49 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_13, [1, 784, 512]), kwargs = {})
#   %permute_36 : Tensor "f32[1, 512, 784][401408, 1, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_49, [0, 2, 1]), kwargs = {})
#   %view_50 : Tensor "f32[1, 512, 28, 28][401408, 1, 14336, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_36, [1, 512, 28, 28]), kwargs = {})
#   %convolution_7 : Tensor "f32[1, 512, 28, 28][401408, 1, 14336, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_50, %arg67_1, %arg68_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 512), kwargs = {})
#   %view_51 : Tensor "f32[1, 512, 784][401408, 1, 512]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_7, [1, 512, 784]), kwargs = {})
#   %permute_37 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_51, [0, 2, 1]), kwargs = {})
#   %mul_30 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_37, 0.5), kwargs = {})
#   %mul_31 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_37, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_31,), kwargs = {})
#   %add_31 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_32 : Tensor "f32[1, 784, 512][401408, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_30, %add_31), kwargs = {})
#   return %mul_32
triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 512, 'x': 1024}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 3211264, 'x': 1607680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 512
    xnumel = 784
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 784*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 512*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4n/c4ndie23fz7zfwr6utj6jx4nruiopoz2wo4hcaso3x66fhqvrnjb.py
# Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_54, x_56, x_64, x_66, x_67], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_9 => permute_25
#   reshape_11 => view_35
#   x_42 => add_20, add_21, mul_20, mul_21, rsqrt_7, sub_7, var_mean_7
#   x_43 => clone_1
#   x_44 => convolution_5
#   x_45 => permute_26
#   x_46 => add_22, add_23, clone_2, mul_22, mul_23, rsqrt_8, sub_8, var_mean_8
#   x_47 => view_36
#   x_54 => add_tensor_11, view_47
#   x_56 => add_28
#   x_64 => add_tensor_10, view_53
#   x_66 => add_32
#   x_67 => add_33, add_34, mul_33, mul_34, rsqrt_12, sub_12, var_mean_12
# Graph fragment:
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0" = PlaceHolder[target=add_23]
#   %arg62_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg62_1]
#   %mm_default_11 : Tensor "f32[784, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_11]
#   %arg70_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %mm_default_10 : Tensor "f32[784, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_10]
#   %add_32 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0" = PlaceHolder[target=add_32]
#   %getitem_43 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=getitem_43]
#   %buf99 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=buf99]
#   %arg71_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg71_1]
#   %arg72_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg72_1]
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_19, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_19, %getitem_27), kwargs = {})
#   %add_20 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 3136, 1][3136, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_20,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg45_1), kwargs = {})
#   %add_21 : Tensor "f32[1, 3136, 32][100352, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg46_1), kwargs = {})
#   %view_35 : Tensor "f32[1, 56, 56, 32][100352, 1792, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_21, [1, 56, 56, -1]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 32, 56, 56][100352, 1, 1792, 32]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_35, [0, 3, 1, 2]), kwargs = {})
#   %clone_1 : Tensor "f32[1, 32, 56, 56][100352, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_5 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_1, %arg47_1, %arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_26 : Tensor "f32[1, 28, 28, 64][50176, 28, 1, 784]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_5, [0, 2, 3, 1]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_26,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_2, %getitem_29), kwargs = {})
#   %add_22 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_22 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_8), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg49_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %arg50_1), kwargs = {})
#   %view_36 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_23, [1, -1, 64]), kwargs = {})
#   %add_tensor_11 : Tensor "f32[784, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg62_1, %mm_default_11), kwargs = {})
#   %view_47 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_11, [1, 784, 64]), kwargs = {})
#   %add_28 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_36, %view_47), kwargs = {})
#   %add_tensor_10 : Tensor "f32[784, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg70_1, %mm_default_10), kwargs = {})
#   %view_53 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_10, [1, 784, 64]), kwargs = {})
#   %add_32 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_28, %view_53), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_32, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_32, %getitem_43), kwargs = {})
#   %add_33 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 1e-06), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %mul_33 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_12), kwargs = {})
#   %mul_34 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_33, %arg71_1), kwargs = {})
#   %add_34 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_34, %arg72_1), kwargs = {})
#   return %add_32,%getitem_43,%buf99,%add_34
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_15 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_15', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1405952}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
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
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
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
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 64*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ph/cphpl3fuvfn4yrftsqcdmns7rvlxf2nqq6rbp75ot6be4jha7twe.py
# Topologically Sorted Source Nodes: [x_73, x_75, x_83, x_85, x_86, reshape_23, permute_19, x_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   permute_19 => permute_51
#   reshape_23 => view_71
#   x_73 => add_tensor_9, view_64
#   x_75 => add_37
#   x_83 => add_tensor_8, view_70
#   x_85 => add_41
#   x_86 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, var_mean_15
#   x_87 => clone_3
# Graph fragment:
#   %add_32 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0" = PlaceHolder[target=add_32]
#   %arg82_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg82_1]
#   %mm_default_9 : Tensor "f32[784, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_9]
#   %arg90_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %mm_default_8 : Tensor "f32[784, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_8]
#   %add_41 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0" = PlaceHolder[target=add_41]
#   %getitem_55 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=getitem_55]
#   %buf126 : Tensor "f32[1, 784, 1][784, 1, 784]cuda:0" = PlaceHolder[target=buf126]
#   %arg91_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg91_1]
#   %arg92_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg92_1]
#   %add_tensor_9 : Tensor "f32[784, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg82_1, %mm_default_9), kwargs = {})
#   %view_64 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_9, [1, 784, 64]), kwargs = {})
#   %add_37 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_32, %view_64), kwargs = {})
#   %add_tensor_8 : Tensor "f32[784, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg90_1, %mm_default_8), kwargs = {})
#   %view_70 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [1, 784, 64]), kwargs = {})
#   %add_41 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_37, %view_70), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_55), kwargs = {})
#   %add_42 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg91_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg92_1), kwargs = {})
#   %view_71 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_43, [1, 28, 28, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_51,), kwargs = {memory_format: torch.contiguous_format})
#   return %add_41,%getitem_55,%buf126,%clone_3
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_16 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_16', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_16', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1004544}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_16(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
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
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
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
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/l6/cl6xdnaevkkzohz3hui72deej42ardf354mlnebdgnpvndqkv7wb.py
# Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_19 => permute_51
#   reshape_23 => view_71
#   x_86 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, var_mean_15
#   x_87 => clone_3
#   x_88 => convolution_10
# Graph fragment:
#   %arg93_1 : Tensor "f32[160, 64, 3, 3][576, 9, 3, 1]cuda:0" = PlaceHolder[target=arg93_1]
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_55), kwargs = {})
#   %add_42 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg91_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg92_1), kwargs = {})
#   %view_71 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_43, [1, 28, 28, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_51,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_10 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_3, %arg93_1, %arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf129
triton_poi_fused_clone_convolution_native_layer_norm_permute_view_17 = async_compile.triton('triton_poi_fused_clone_convolution_native_layer_norm_permute_view_17', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_clone_convolution_native_layer_norm_permute_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 737280, 'x': 368640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_convolution_native_layer_norm_permute_view_17(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 10240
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


# kernel path: /workspace/work/survey/cache/ip/cip7vhjkmiplfqmmuzjmflybj3757wl3iwkptoxop6r2mr46xrgr.py
# Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_92], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_19 => permute_51
#   reshape_23 => view_71
#   x_86 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, var_mean_15
#   x_87 => clone_3
#   x_88 => convolution_10
#   x_89 => permute_52
#   x_90 => add_44, add_45, clone_4, mul_44, mul_45, rsqrt_16, sub_16, var_mean_16
#   x_91 => view_72
#   x_92 => add_46, add_47, mul_46, mul_47, rsqrt_17, sub_17, var_mean_17
# Graph fragment:
#   %buf130 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0" = PlaceHolder[target=buf130]
#   %arg94_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %getitem_57 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_57]
#   %buf132 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf132]
#   %arg95_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %arg96_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0" = PlaceHolder[target=add_45]
#   %getitem_59 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_59]
#   %buf136 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf136]
#   %arg97_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg97_1]
#   %arg98_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg98_1]
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_55), kwargs = {})
#   %add_42 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg91_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg92_1), kwargs = {})
#   %view_71 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_43, [1, 28, 28, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_51,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_10 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_3, %arg93_1, %arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_52 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_10, [0, 2, 3, 1]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_52,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_4, %getitem_57), kwargs = {})
#   %add_44 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %mul_44 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_16), kwargs = {})
#   %mul_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %arg95_1), kwargs = {})
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %arg96_1), kwargs = {})
#   %view_72 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, -1, 160]), kwargs = {})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_72, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_72, %getitem_59), kwargs = {})
#   %add_46 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_58, 1e-06), kwargs = {})
#   %rsqrt_17 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_46 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_17), kwargs = {})
#   %mul_47 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %arg97_1), kwargs = {})
#   %add_47 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %arg98_1), kwargs = {})
#   return %getitem_57,%buf132,%add_45,%getitem_59,%buf136,%add_47
triton_per_fused_clone_convolution_native_layer_norm_permute_view_18 = async_compile.triton('triton_per_fused_clone_convolution_native_layer_norm_permute_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_clone_convolution_native_layer_norm_permute_view_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 8, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 755840}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_clone_convolution_native_layer_norm_permute_view_18(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp49 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp51 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 160.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])
    tmp31 = tl.where(r0_mask & xmask, tmp29, 0)
    tmp32 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(r0_mask & xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = (tmp35 / tmp10)
    tmp37 = tmp29 - tmp36
    tmp38 = tmp37 * tmp37
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
    tmp41 = tl.where(r0_mask & xmask, tmp39, 0)
    tmp42 = tl.sum(tmp41, 1)[:, None].to(tl.float32)
    tmp43 = tmp28 - tmp36
    tmp44 = (tmp42 / tmp19)
    tmp45 = tl.full([1, 1], 1e-06, tl.float32)
    tmp46 = tmp44 + tmp45
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp43 * tmp47
    tmp50 = tmp48 * tmp49
    tmp52 = tmp50 + tmp51
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp28, r0_mask & xmask)
    tl.store(out_ptr4 + (r0_1 + 160*x0), tmp52, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ik/cikzf5nuj7y6lucmsggzbzg3mn3jaxcv7ebphyhi2mg6wkags67o.py
# Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11], Original ATen: [aten.permute, aten.view, aten.convolution]
# Source node to ATen node mapping:
#   conv2d_11 => convolution_11
#   permute_22 => permute_55
#   x_93 => view_76
# Graph fragment:
#   %arg101_1 : Tensor "f32[160, 160, 2, 2][640, 4, 2, 1]cuda:0" = PlaceHolder[target=arg101_1]
#   %permute_55 : Tensor "f32[1, 160, 196][31360, 1, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_47, [0, 2, 1]), kwargs = {})
#   %view_76 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_55, [1, 160, 14, 14]), kwargs = {})
#   %convolution_11 : Tensor "f32[1, 160, 7, 7][7840, 1, 1120, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_76, %arg101_1, %arg102_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf139
triton_poi_fused_convolution_permute_view_19 = async_compile.triton('triton_poi_fused_convolution_permute_view_19', '''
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
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_permute_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 819200, 'x': 204800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_permute_view_19(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 25600
    xnumel = 4
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 160)
    y1 = yindex // 160
    tmp0 = tl.load(in_ptr0 + (x2 + 4*y3), xmask)
    tl.store(out_ptr0 + (y0 + 160*x2 + 640*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gr/cgrwp7yob4uj6w3af5tgyi2wwqine3tkbdfjis4ub6l447fzccq3.py
# Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11, reshape_27, x_94, x_95], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
# Source node to ATen node mapping:
#   conv2d_11 => convolution_11
#   permute_22 => permute_55
#   reshape_27 => view_77
#   x_93 => view_76
#   x_94 => permute_56
#   x_95 => add_48, add_49, mul_48, mul_49, rsqrt_18, sub_18, var_mean_18
# Graph fragment:
#   %buf140 : Tensor "f32[1, 160, 7, 7][7840, 1, 1120, 160]cuda:0" = PlaceHolder[target=buf140]
#   %arg102_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg102_1]
#   %getitem_61 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_61]
#   %buf142 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf142]
#   %arg103_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg103_1]
#   %arg104_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %permute_55 : Tensor "f32[1, 160, 196][31360, 1, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_47, [0, 2, 1]), kwargs = {})
#   %view_76 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_55, [1, 160, 14, 14]), kwargs = {})
#   %convolution_11 : Tensor "f32[1, 160, 7, 7][7840, 1, 1120, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_76, %arg101_1, %arg102_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view_77 : Tensor "f32[1, 160, 49][7840, 1, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_11, [1, 160, 49]), kwargs = {})
#   %permute_56 : Tensor "f32[1, 49, 160][7840, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_77, [0, 2, 1]), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%permute_56, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 49, 160][7840, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%permute_56, %getitem_61), kwargs = {})
#   %add_48 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_60, 1e-05), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %mul_48 : Tensor "f32[1, 49, 160][7840, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_49 : Tensor "f32[1, 49, 160][7840, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_48, %arg103_1), kwargs = {})
#   %add_49 : Tensor "f32[1, 49, 160][7840, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_49, %arg104_1), kwargs = {})
#   return %getitem_61,%buf142,%add_49
triton_per_fused_convolution_native_layer_norm_permute_view_20 = async_compile.triton('triton_per_fused_convolution_native_layer_norm_permute_view_20', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_convolution_native_layer_norm_permute_view_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 96000}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_convolution_native_layer_norm_permute_view_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 160.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp28, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2r/c2rtj2scl465tk45hluicujlc73u7cipvdukfik74bgle2zwoj5l.py
# Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_98, x_100, x_101], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_19 => permute_51
#   reshape_23 => view_71
#   x_100 => add_50
#   x_101 => add_51, add_52, mul_50, mul_51, rsqrt_19, sub_19, var_mean_19
#   x_86 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, var_mean_15
#   x_87 => clone_3
#   x_88 => convolution_10
#   x_89 => permute_52
#   x_90 => add_44, add_45, clone_4, mul_44, mul_45, rsqrt_16, sub_16, var_mean_16
#   x_91 => view_72
#   x_98 => add_tensor_7, view_83
# Graph fragment:
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0" = PlaceHolder[target=add_45]
#   %arg108_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %mm_default_7 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_7]
#   %getitem_69 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_69]
#   %buf154 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf154]
#   %arg109_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %arg110_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_55), kwargs = {})
#   %add_42 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg91_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg92_1), kwargs = {})
#   %view_71 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_43, [1, 28, 28, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_51,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_10 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_3, %arg93_1, %arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_52 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_10, [0, 2, 3, 1]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_52,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_4, %getitem_57), kwargs = {})
#   %add_44 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %mul_44 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_16), kwargs = {})
#   %mul_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %arg95_1), kwargs = {})
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %arg96_1), kwargs = {})
#   %view_72 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, -1, 160]), kwargs = {})
#   %add_tensor_7 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg108_1, %mm_default_7), kwargs = {})
#   %view_83 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_7, [1, 196, 160]), kwargs = {})
#   %add_50 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_72, %view_83), kwargs = {})
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_50, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_50, %getitem_69), kwargs = {})
#   %add_51 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_68, 1e-06), kwargs = {})
#   %rsqrt_19 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_51,), kwargs = {})
#   %mul_50 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
#   %mul_51 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_50, %arg109_1), kwargs = {})
#   %add_52 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_51, %arg110_1), kwargs = {})
#   return %getitem_69,%buf154,%add_52
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 503680}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 160.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 160*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sv/csvqqtecg2pzmtv45vokdh75clorn6temamqtadlsehh4nhp5ugc.py
# Topologically Sorted Source Nodes: [x_102, transpose_13, x_103, x_104, flatten_4, x_105, x_106], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
# Source node to ATen node mapping:
#   flatten_4 => view_87
#   transpose_13 => permute_62
#   x_102 => view_85
#   x_103 => view_86
#   x_104 => convolution_12
#   x_105 => permute_63
#   x_106 => add_53, erf_4, mul_52, mul_53, mul_54
# Graph fragment:
#   %buf158 : Tensor "f32[1, 640, 14, 14][125440, 196, 14, 1]cuda:0" = PlaceHolder[target=buf158]
#   %arg114_1 : Tensor "f32[640][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %view_85 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_23, [1, 196, 640]), kwargs = {})
#   %permute_62 : Tensor "f32[1, 640, 196][125440, 1, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_85, [0, 2, 1]), kwargs = {})
#   %view_86 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_62, [1, 640, 14, 14]), kwargs = {})
#   %convolution_12 : Tensor "f32[1, 640, 14, 14][125440, 1, 8960, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_86, %arg113_1, %arg114_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 640), kwargs = {})
#   %view_87 : Tensor "f32[1, 640, 196][125440, 1, 640]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_12, [1, 640, 196]), kwargs = {})
#   %permute_63 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_87, [0, 2, 1]), kwargs = {})
#   %mul_52 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_63, 0.5), kwargs = {})
#   %mul_53 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_63, 0.7071067811865476), kwargs = {})
#   %erf_4 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_53,), kwargs = {})
#   %add_53 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_4, 1), kwargs = {})
#   %mul_54 : Tensor "f32[1, 196, 640][125440, 640, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_52, %add_53), kwargs = {})
#   return %mul_54
triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 256}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1003520, 'x': 504320}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 640
    xnumel = 196
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 196*y0), xmask & ymask)
    tmp1 = tl.load(in_ptr1 + (y0), ymask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 640*x1), tmp10, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/tn/ctnjombxkw4rjths3flfdvqkvh4ze2ri7ech47kpirj57zg23jjv.py
# Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_98, x_100, x_108, x_110, x_111], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_19 => permute_51
#   reshape_23 => view_71
#   x_100 => add_50
#   x_108 => add_tensor_6, view_89
#   x_110 => add_54
#   x_111 => add_55, add_56, mul_55, mul_56, rsqrt_20, sub_20, var_mean_20
#   x_86 => add_42, add_43, mul_42, mul_43, rsqrt_15, sub_15, var_mean_15
#   x_87 => clone_3
#   x_88 => convolution_10
#   x_89 => permute_52
#   x_90 => add_44, add_45, clone_4, mul_44, mul_45, rsqrt_16, sub_16, var_mean_16
#   x_91 => view_72
#   x_98 => add_tensor_7, view_83
# Graph fragment:
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0" = PlaceHolder[target=add_45]
#   %arg108_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg108_1]
#   %mm_default_7 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_7]
#   %arg116_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %mm_default_6 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %add_54 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0" = PlaceHolder[target=add_54]
#   %getitem_71 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_71]
#   %buf163 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf163]
#   %arg117_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg117_1]
#   %arg118_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_55), kwargs = {})
#   %add_42 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_54, 1e-06), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 784, 1][784, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_42 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_15), kwargs = {})
#   %mul_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_42, %arg91_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 784, 64][50176, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_43, %arg92_1), kwargs = {})
#   %view_71 : Tensor "f32[1, 28, 28, 64][50176, 1792, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_43, [1, 28, 28, -1]), kwargs = {})
#   %permute_51 : Tensor "f32[1, 64, 28, 28][50176, 1, 1792, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [0, 3, 1, 2]), kwargs = {})
#   %clone_3 : Tensor "f32[1, 64, 28, 28][50176, 784, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_51,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_10 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_3, %arg93_1, %arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_52 : Tensor "f32[1, 14, 14, 160][31360, 14, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_10, [0, 2, 3, 1]), kwargs = {})
#   %clone_4 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_52,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_4, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_4, %getitem_57), kwargs = {})
#   %add_44 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-05), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_44,), kwargs = {})
#   %mul_44 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_16), kwargs = {})
#   %mul_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_44, %arg95_1), kwargs = {})
#   %add_45 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_45, %arg96_1), kwargs = {})
#   %view_72 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_45, [1, -1, 160]), kwargs = {})
#   %add_tensor_7 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg108_1, %mm_default_7), kwargs = {})
#   %view_83 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_7, [1, 196, 160]), kwargs = {})
#   %add_50 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_72, %view_83), kwargs = {})
#   %add_tensor_6 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg116_1, %mm_default_6), kwargs = {})
#   %view_89 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 196, 160]), kwargs = {})
#   %add_54 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_50, %view_89), kwargs = {})
#   %var_mean_20 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_54, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_54, %getitem_71), kwargs = {})
#   %add_55 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_70, 1e-06), kwargs = {})
#   %rsqrt_20 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_55,), kwargs = {})
#   %mul_55 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_20), kwargs = {})
#   %mul_56 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_55, %arg117_1), kwargs = {})
#   %add_56 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_56, %arg118_1), kwargs = {})
#   return %add_54,%getitem_71,%buf163,%add_56
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_23 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_23', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 880640}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_23(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 160.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 160*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/se/csekexdem54b3r2dctmexve5ex6fboitqd6dqtci3ovorc44atet.py
# Topologically Sorted Source Nodes: [x_117, x_119, x_127, x_129, x_130, reshape_35, permute_29, x_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   permute_29 => permute_77
#   reshape_35 => view_107
#   x_117 => add_tensor_5, view_100
#   x_119 => add_59
#   x_127 => add_tensor_4, view_106
#   x_129 => add_63
#   x_130 => add_64, add_65, mul_64, mul_65, rsqrt_23, sub_23, var_mean_23
#   x_131 => clone_5
# Graph fragment:
#   %add_54 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0" = PlaceHolder[target=add_54]
#   %arg128_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %mm_default_5 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %arg136_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg136_1]
#   %mm_default_4 : Tensor "f32[196, 160][160, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %add_63 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0" = PlaceHolder[target=add_63]
#   %getitem_83 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=getitem_83]
#   %buf190 : Tensor "f32[1, 196, 1][196, 1, 196]cuda:0" = PlaceHolder[target=buf190]
#   %arg137_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg137_1]
#   %arg138_1 : Tensor "f32[160][1]cuda:0" = PlaceHolder[target=arg138_1]
#   %add_tensor_5 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg128_1, %mm_default_5), kwargs = {})
#   %view_100 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 196, 160]), kwargs = {})
#   %add_59 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_54, %view_100), kwargs = {})
#   %add_tensor_4 : Tensor "f32[196, 160][160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg136_1, %mm_default_4), kwargs = {})
#   %view_106 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 196, 160]), kwargs = {})
#   %add_63 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_106), kwargs = {})
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_83), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-06), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg137_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg138_1), kwargs = {})
#   %view_107 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_65, [1, 14, 14, -1]), kwargs = {})
#   %permute_77 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 3, 1, 2]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_77,), kwargs = {memory_format: torch.contiguous_format})
#   return %add_63,%getitem_83,%buf190,%clone_5
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 256},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 629760}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
    r0_numel = 160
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 160*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 160, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 160.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 160*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3c/c3ctomnfq7szbdlgdw6yuddhjz53oqpkiprir2446bnufbzcldwd.py
# Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_29 => permute_77
#   reshape_35 => view_107
#   x_130 => add_64, add_65, mul_64, mul_65, rsqrt_23, sub_23, var_mean_23
#   x_131 => clone_5
#   x_132 => convolution_15
# Graph fragment:
#   %arg139_1 : Tensor "f32[256, 160, 3, 3][1440, 9, 3, 1]cuda:0" = PlaceHolder[target=arg139_1]
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_83), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-06), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg137_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg138_1), kwargs = {})
#   %view_107 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_65, [1, 14, 14, -1]), kwargs = {})
#   %permute_77 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 3, 1, 2]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_77,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_15 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_5, %arg139_1, %arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf193
triton_poi_fused_clone_convolution_native_layer_norm_permute_view_25 = async_compile.triton('triton_poi_fused_clone_convolution_native_layer_norm_permute_view_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 65536, 'x': 16}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_clone_convolution_native_layer_norm_permute_view_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 2949120, 'x': 1474560}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_convolution_native_layer_norm_permute_view_25(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 40960
    xnumel = 9
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x2 = xindex
    y3 = yindex
    y0 = (yindex % 160)
    y1 = yindex // 160
    tmp0 = tl.load(in_ptr0 + (x2 + 9*y3), xmask)
    tl.store(out_ptr0 + (y0 + 160*x2 + 1440*y1), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/q4/cq4z6rf676p7b5x4dnexmpe4xm7a2llfe3veja2cdusojpr3ktlf.py
# Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_136], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
# Source node to ATen node mapping:
#   permute_29 => permute_77
#   reshape_35 => view_107
#   x_130 => add_64, add_65, mul_64, mul_65, rsqrt_23, sub_23, var_mean_23
#   x_131 => clone_5
#   x_132 => convolution_15
#   x_133 => permute_78
#   x_134 => add_66, add_67, clone_6, mul_66, mul_67, rsqrt_24, sub_24, var_mean_24
#   x_135 => view_108
#   x_136 => add_68, add_69, mul_68, mul_69, rsqrt_25, sub_25, var_mean_25
# Graph fragment:
#   %buf194 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0" = PlaceHolder[target=buf194]
#   %arg140_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg140_1]
#   %getitem_85 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_85]
#   %buf196 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf196]
#   %arg141_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg141_1]
#   %arg142_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg142_1]
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0" = PlaceHolder[target=add_67]
#   %getitem_87 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_87]
#   %buf200 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf200]
#   %arg143_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg143_1]
#   %arg144_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg144_1]
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_83), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-06), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg137_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg138_1), kwargs = {})
#   %view_107 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_65, [1, 14, 14, -1]), kwargs = {})
#   %permute_77 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 3, 1, 2]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_77,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_15 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_5, %arg139_1, %arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_78 : Tensor "f32[1, 7, 7, 256][12544, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_78,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_6, %getitem_85), kwargs = {})
#   %add_66 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_84, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %mul_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg141_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg142_1), kwargs = {})
#   %view_108 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, -1, 256]), kwargs = {})
#   %var_mean_25 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_108, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_25 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_108, %getitem_87), kwargs = {})
#   %add_68 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_86, 1e-06), kwargs = {})
#   %rsqrt_25 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_68,), kwargs = {})
#   %mul_68 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_25, %rsqrt_25), kwargs = {})
#   %mul_69 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_68, %arg143_1), kwargs = {})
#   %add_69 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_69, %arg144_1), kwargs = {})
#   return %getitem_85,%buf196,%add_67,%getitem_87,%buf200,%add_69
triton_per_fused_clone_convolution_native_layer_norm_permute_view_26 = async_compile.triton('triton_per_fused_clone_convolution_native_layer_norm_permute_view_26', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_clone_convolution_native_layer_norm_permute_view_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 8, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 306176}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_clone_convolution_native_layer_norm_permute_view_26(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp25 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp27 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp49 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp51 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp5 = tl.where(xmask, tmp3, 0)
    tmp6 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp3 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tmp2 - tmp11
    tmp19 = tl.full([1, 1], 256.0, tl.float32)
    tmp20 = (tmp17 / tmp19)
    tmp21 = tl.full([1, 1], 1e-05, tl.float32)
    tmp22 = tmp20 + tmp21
    tmp23 = libdevice.rsqrt(tmp22)
    tmp24 = tmp18 * tmp23
    tmp26 = tmp24 * tmp25
    tmp28 = tmp26 + tmp27
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])
    tmp31 = tl.where(xmask, tmp29, 0)
    tmp32 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = (tmp35 / tmp10)
    tmp37 = tmp29 - tmp36
    tmp38 = tmp37 * tmp37
    tmp39 = tl.broadcast_to(tmp38, [XBLOCK, R0_BLOCK])
    tmp41 = tl.where(xmask, tmp39, 0)
    tmp42 = tl.sum(tmp41, 1)[:, None].to(tl.float32)
    tmp43 = tmp28 - tmp36
    tmp44 = (tmp42 / tmp19)
    tmp45 = tl.full([1, 1], 1e-06, tl.float32)
    tmp46 = tmp44 + tmp45
    tmp47 = libdevice.rsqrt(tmp46)
    tmp48 = tmp43 * tmp47
    tmp50 = tmp48 * tmp49
    tmp52 = tmp50 + tmp51
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp28, xmask)
    tl.store(out_ptr4 + (r0_1 + 256*x0), tmp52, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/v5/cv5mcole6s4cnlkmahepownu3awcjm2cm5imeksib7sqm7yjksjt.py
# Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_139, x_141, x_142], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_29 => permute_77
#   reshape_35 => view_107
#   x_130 => add_64, add_65, mul_64, mul_65, rsqrt_23, sub_23, var_mean_23
#   x_131 => clone_5
#   x_132 => convolution_15
#   x_133 => permute_78
#   x_134 => add_66, add_67, clone_6, mul_66, mul_67, rsqrt_24, sub_24, var_mean_24
#   x_135 => view_108
#   x_139 => add_tensor_3, view_117
#   x_141 => add_70
#   x_142 => add_71, add_72, mul_70, mul_71, rsqrt_26, sub_26, var_mean_26
# Graph fragment:
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0" = PlaceHolder[target=add_67]
#   %arg150_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %mm_default_3 : Tensor "f32[49, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %getitem_95 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_95]
#   %buf212 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf212]
#   %arg151_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %arg152_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg152_1]
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_83), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-06), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg137_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg138_1), kwargs = {})
#   %view_107 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_65, [1, 14, 14, -1]), kwargs = {})
#   %permute_77 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 3, 1, 2]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_77,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_15 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_5, %arg139_1, %arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_78 : Tensor "f32[1, 7, 7, 256][12544, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_78,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_6, %getitem_85), kwargs = {})
#   %add_66 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_84, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %mul_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg141_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg142_1), kwargs = {})
#   %view_108 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, -1, 256]), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg150_1, %mm_default_3), kwargs = {})
#   %view_117 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 49, 256]), kwargs = {})
#   %add_70 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_108, %view_117), kwargs = {})
#   %var_mean_26 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_70, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_26 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_70, %getitem_95), kwargs = {})
#   %add_71 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_94, 1e-06), kwargs = {})
#   %rsqrt_26 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_71,), kwargs = {})
#   %mul_70 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_26, %rsqrt_26), kwargs = {})
#   %mul_71 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_70, %arg151_1), kwargs = {})
#   %add_72 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_71, %arg152_1), kwargs = {})
#   return %getitem_95,%buf212,%add_72
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 203776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 256.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 256*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bx/cbxvyodx3concozrtvpx74dkwav2t4h3a4w75kxg4snnf4seyw2n.py
# Topologically Sorted Source Nodes: [x_143, transpose_19, x_144, x_145, flatten_6, x_146, x_147], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
# Source node to ATen node mapping:
#   flatten_6 => view_121
#   transpose_19 => permute_86
#   x_143 => view_119
#   x_144 => view_120
#   x_145 => convolution_16
#   x_146 => permute_87
#   x_147 => add_73, erf_6, mul_72, mul_73, mul_74
# Graph fragment:
#   %buf216 : Tensor "f32[1, 1024, 7, 7][50176, 49, 7, 1]cuda:0" = PlaceHolder[target=buf216]
#   %arg156_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %view_119 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [1, 49, 1024]), kwargs = {})
#   %permute_86 : Tensor "f32[1, 1024, 49][50176, 1, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_119, [0, 2, 1]), kwargs = {})
#   %view_120 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_86, [1, 1024, 7, 7]), kwargs = {})
#   %convolution_16 : Tensor "f32[1, 1024, 7, 7][50176, 1, 7168, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_120, %arg155_1, %arg156_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024), kwargs = {})
#   %view_121 : Tensor "f32[1, 1024, 49][50176, 1, 1024]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_16, [1, 1024, 49]), kwargs = {})
#   %permute_87 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.permute.default](args = (%view_121, [0, 2, 1]), kwargs = {})
#   %mul_72 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_87, 0.5), kwargs = {})
#   %mul_73 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%permute_87, 0.7071067811865476), kwargs = {})
#   %erf_6 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_73,), kwargs = {})
#   %add_73 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_6, 1), kwargs = {})
#   %mul_74 : Tensor "f32[1, 49, 1024][50176, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_72, %add_73), kwargs = {})
#   return %mul_74
triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28 = async_compile.triton('triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 1024, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 401408, 'x': 204800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1024
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    x1 = xindex
    y0 = yindex
    tmp0 = tl.load(in_ptr0 + (x1 + 49*y0), xmask)
    tmp1 = tl.load(in_ptr1 + (y0), None, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1, 1], 0.5, tl.float32)
    tmp4 = tmp2 * tmp3
    tmp5 = tl.full([1, 1], 0.7071067811865476, tl.float32)
    tmp6 = tmp2 * tmp5
    tmp7 = libdevice.erf(tmp6)
    tmp8 = tl.full([1, 1], 1.0, tl.float32)
    tmp9 = tmp7 + tmp8
    tmp10 = tmp4 * tmp9
    tl.store(out_ptr0 + (y0 + 1024*x1), tmp10, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/u5/cu5rst6vfvgmrm5jxss7vd7s3ryurdxsfppe4txvfgdtblozjeq6.py
# Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_139, x_141, x_149, x_151, x_152], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   permute_29 => permute_77
#   reshape_35 => view_107
#   x_130 => add_64, add_65, mul_64, mul_65, rsqrt_23, sub_23, var_mean_23
#   x_131 => clone_5
#   x_132 => convolution_15
#   x_133 => permute_78
#   x_134 => add_66, add_67, clone_6, mul_66, mul_67, rsqrt_24, sub_24, var_mean_24
#   x_135 => view_108
#   x_139 => add_tensor_3, view_117
#   x_141 => add_70
#   x_149 => add_tensor_2, view_123
#   x_151 => add_74
#   x_152 => add_75, add_76, mul_75, mul_76, rsqrt_27, sub_27, var_mean_27
# Graph fragment:
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0" = PlaceHolder[target=add_67]
#   %arg150_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %mm_default_3 : Tensor "f32[49, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %arg158_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg158_1]
#   %mm_default_2 : Tensor "f32[49, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %add_74 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0" = PlaceHolder[target=add_74]
#   %getitem_97 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_97]
#   %buf221 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf221]
#   %arg159_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg159_1]
#   %arg160_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg160_1]
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_83), kwargs = {})
#   %add_64 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_82, 1e-06), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 196, 1][196, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_64 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_23), kwargs = {})
#   %mul_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_64, %arg137_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 196, 160][31360, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_65, %arg138_1), kwargs = {})
#   %view_107 : Tensor "f32[1, 14, 14, 160][31360, 2240, 160, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_65, [1, 14, 14, -1]), kwargs = {})
#   %permute_77 : Tensor "f32[1, 160, 14, 14][31360, 1, 2240, 160]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_107, [0, 3, 1, 2]), kwargs = {})
#   %clone_5 : Tensor "f32[1, 160, 14, 14][31360, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_77,), kwargs = {memory_format: torch.contiguous_format})
#   %convolution_15 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%clone_5, %arg139_1, %arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute_78 : Tensor "f32[1, 7, 7, 256][12544, 7, 1, 49]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution_15, [0, 2, 3, 1]), kwargs = {})
#   %clone_6 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute_78,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone_6, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone_6, %getitem_85), kwargs = {})
#   %add_66 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_84, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_66,), kwargs = {})
#   %mul_66 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %mul_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_66, %arg141_1), kwargs = {})
#   %add_67 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_67, %arg142_1), kwargs = {})
#   %view_108 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%add_67, [1, -1, 256]), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg150_1, %mm_default_3), kwargs = {})
#   %view_117 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 49, 256]), kwargs = {})
#   %add_70 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_108, %view_117), kwargs = {})
#   %add_tensor_2 : Tensor "f32[49, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg158_1, %mm_default_2), kwargs = {})
#   %view_123 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [1, 49, 256]), kwargs = {})
#   %add_74 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_70, %view_123), kwargs = {})
#   %var_mean_27 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_74, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_27 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_74, %getitem_97), kwargs = {})
#   %add_75 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_96, 1e-06), kwargs = {})
#   %rsqrt_27 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_75,), kwargs = {})
#   %mul_75 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_27, %rsqrt_27), kwargs = {})
#   %mul_76 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_75, %arg159_1), kwargs = {})
#   %add_76 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_76, %arg160_1), kwargs = {})
#   return %add_74,%getitem_97,%buf221,%add_76
triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_29 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_29', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 355328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp31 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp33 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 256.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 256*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4w/c4wzqadrgcfyd2y5lusik4hzesdc3uwpxqa5zrsldyupwlerchb7.py
# Topologically Sorted Source Nodes: [x_155, x_157, x_165, x_167, x_168], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_155 => add_tensor_1, view_132
#   x_157 => add_77
#   x_165 => add_tensor, view_138
#   x_167 => add_81
#   x_168 => var_mean_29
# Graph fragment:
#   %add_74 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0" = PlaceHolder[target=add_74]
#   %arg166_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg166_1]
#   %mm_default_1 : Tensor "f32[49, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_1]
#   %arg174_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg174_1]
#   %mm_default : Tensor "f32[49, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_81 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0" = PlaceHolder[target=add_81]
#   %add_tensor_1 : Tensor "f32[49, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg166_1, %mm_default_1), kwargs = {})
#   %view_132 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_1, [1, 49, 256]), kwargs = {})
#   %add_77 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_74, %view_132), kwargs = {})
#   %add_tensor : Tensor "f32[49, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg174_1, %mm_default), kwargs = {})
#   %view_138 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 49, 256]), kwargs = {})
#   %add_81 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_77, %view_138), kwargs = {})
#   %var_mean_29 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_81, [2]), kwargs = {correction: 0, keepdim: True})
#   return %add_81,%getitem_107,%buf242
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_30 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_30', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 784, 'r0_': 252928}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp8, xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bo/cboa5z6a4pig3c33tf3z4e4kembntdesweyyz3bi2gf2uwcfywhj.py
# Topologically Sorted Source Nodes: [x_168, reshape_43, permute_35, x_169, x_170], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.mean]
# Source node to ATen node mapping:
#   permute_35 => permute_99
#   reshape_43 => view_139
#   x_168 => add_82, add_83, mul_82, mul_83, rsqrt_29, sub_29, var_mean_29
#   x_169 => clone_7
#   x_170 => mean
# Graph fragment:
#   %add_81 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0" = PlaceHolder[target=add_81]
#   %getitem_107 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=getitem_107]
#   %buf242 : Tensor "f32[1, 49, 1][49, 1, 49]cuda:0" = PlaceHolder[target=buf242]
#   %arg175_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %arg176_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg176_1]
#   %buf244 : Tensor "f32[1, 256][256, 1]cuda:0" = PlaceHolder[target=buf244]
#   %var_mean_29 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_81, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_29 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_81, %getitem_107), kwargs = {})
#   %add_82 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_106, 1e-06), kwargs = {})
#   %rsqrt_29 : Tensor "f32[1, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_82,), kwargs = {})
#   %mul_82 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_29, %rsqrt_29), kwargs = {})
#   %mul_83 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_82, %arg175_1), kwargs = {})
#   %add_83 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_83, %arg176_1), kwargs = {})
#   %view_139 : Tensor "f32[1, 7, 7, 256][12544, 1792, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_83, [1, 7, 7, -1]), kwargs = {})
#   %permute_99 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_139, [0, 3, 1, 2]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_99,), kwargs = {memory_format: torch.contiguous_format})
#   %mean : Tensor "f32[1, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%clone_7, [-1, -2]), kwargs = {})
#   return %buf244,%mean
triton_per_fused_clone_mean_native_layer_norm_permute_view_31 = async_compile.triton('triton_per_fused_clone_mean_native_layer_norm_permute_view_31', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_clone_mean_native_layer_norm_permute_view_31', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 54272, 'r0_': 392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_clone_mean_native_layer_norm_permute_view_31(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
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
    tmp0 = tl.load(in_ptr0 + (x0 + 256*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 256.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-06, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(r0_mask & xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = tl.full([1, 1], 49.0, tl.float32)
    tmp19 = (tmp17 / tmp18)
    tl.store(in_out_ptr0 + (x0), tmp19, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1 = args
        args.clear()
        assert_size_stride(arg2_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 50176, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (32, 3, 7, 7), (147, 49, 7, 1), 'input')
            buf1 = empty_strided_cuda((32, 3, 7, 7), (147, 1, 21, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 96, 49, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(4, 4), padding=(3, 3), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 32, 56, 56), (100352, 1, 1792, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1, arg5_1, arg6_1), ((32, ), (32, ), (32, ), (32, ), (32, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf6 = reinterpret_tensor(buf2, (1, 56, 56, 32), (100352, 1792, 32, 1), 0); del buf2  # reuse
            buf10 = empty_strided_cuda((1, 3136, 32), (100352, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_4], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_2.run(buf6, arg1_1, arg3_1, arg4_1, arg5_1, arg6_1, buf10, 3136, 32, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            del arg5_1
            del arg6_1
            assert_size_stride(arg9_1, (32, 32, 8, 8), (2048, 64, 8, 1), 'input')
            buf11 = empty_strided_cuda((32, 32, 8, 8), (2048, 1, 256, 32), torch.float32)
            # Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_3.run(arg9_1, buf11, 1024, 64, stream=raw_stream0)
            del arg9_1
            # Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf12 = extern_kernels.convolution(reinterpret_tensor(buf10, (1, 32, 56, 56), (32, 1, 1792, 32), 0), buf11, stride=(8, 8), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf12, (1, 32, 7, 7), (1568, 1, 224, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf11
            assert_size_stride_grouped((arg10_1, arg11_1, arg12_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf16 = reinterpret_tensor(buf12, (1, 49, 32), (1568, 32, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1, reshape_3, x_6, x_7], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_4.run(buf16, arg10_1, arg11_1, arg12_1, 49, 32, stream=raw_stream0)
            del arg10_1
            del arg11_1
            del arg12_1
            assert_size_stride_grouped((arg14_1, arg13_1), ((64, ), (64, 32)), ((1, ), (32, 1)), 'input')
            buf17 = empty_strided_cuda((49, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_2, x_5, conv2d_1, reshape_3, x_6, x_7, linear_1], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg14_1, reinterpret_tensor(buf16, (49, 32), (32, 1), 0), reinterpret_tensor(arg13_1, (32, 64), (1, 32), 0), alpha=1, beta=1, out=buf17)
            del arg13_1
            del arg14_1
            del buf16
            assert_size_stride_grouped((arg8_1, arg7_1), ((32, ), (32, 32)), ((1, ), (32, 1)), 'input')
            buf18 = empty_strided_cuda((3136, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg8_1, reinterpret_tensor(buf10, (3136, 32), (32, 1), 0), reinterpret_tensor(arg7_1, (32, 32), (1, 32), 0), alpha=1, beta=1, out=buf18)
            del arg7_1
            del arg8_1
            del buf10
            # Topologically Sorted Source Nodes: [linear_1, reshape_4, kv, unbind, linear, reshape_1, q, x_8], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf18, (1, 1, 3136, 32), (100352, 32, 32, 1), 0), reinterpret_tensor(buf17, (1, 1, 49, 32), (3136, 32, 64, 1), 0), reinterpret_tensor(buf17, (1, 1, 49, 32), (3136, 32, 64, 1), 32), None, False)
            del buf17
            buf20 = buf19[0]
            assert_tensor_metadata(buf20, (1, 1, 3136, 32), (100352, 32, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf20, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf19
            assert_size_stride(arg15_1, (32, 32), (32, 1), 'input')
            buf24 = buf18; del buf18  # reuse
            # Topologically Sorted Source Nodes: [transpose, x_9, x_10], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf20, (3136, 32), (32, 1), 0), reinterpret_tensor(arg15_1, (32, 32), (1, 32), 0), out=buf24)
            del arg15_1
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf28 = reinterpret_tensor(buf20, (1, 3136, 32), (100352, 32, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_10, x_12, x_13], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5.run(buf6, arg16_1, buf24, arg17_1, arg18_1, buf28, 3136, 32, stream=raw_stream0)
            del arg17_1
            del arg18_1
            assert_size_stride_grouped((arg20_1, arg19_1), ((256, ), (256, 32)), ((1, ), (32, 1)), 'input')
            buf29 = empty_strided_cuda((3136, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_10, x_12, x_13, x_14], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.addmm, aten._unsafe_view, aten.add, aten.t]
            extern_kernels.addmm(arg20_1, reinterpret_tensor(buf28, (3136, 32), (32, 1), 0), reinterpret_tensor(arg19_1, (32, 256), (1, 32), 0), alpha=1, beta=1, out=buf29)
            del arg19_1
            del arg20_1
            del buf28
            assert_size_stride(arg21_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_14, transpose_1, x_15, x_16], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf30 = extern_kernels.convolution(reinterpret_tensor(buf29, (1, 256, 56, 56), (256, 1, 14336, 256), 0), arg21_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf30, (1, 256, 56, 56), (802816, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg21_1
            assert_size_stride(arg22_1, (256, ), (1, ), 'input')
            buf31 = reinterpret_tensor(buf29, (1, 3136, 256), (802816, 256, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [x_14, transpose_1, x_15, x_16, flatten, x_17, x_18], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6.run(buf30, arg22_1, buf31, 256, 3136, stream=raw_stream0)
            del arg22_1
            del buf30
            assert_size_stride(arg23_1, (32, 256), (256, 1), 'input')
            buf32 = empty_strided_cuda((3136, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_14, transpose_1, x_15, x_16, flatten, x_17, x_18, x_20], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf31, (3136, 256), (256, 1), 0), reinterpret_tensor(arg23_1, (256, 32), (1, 256), 0), out=buf32)
            del arg23_1
            assert_size_stride_grouped((arg24_1, arg25_1, arg26_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf33 = reinterpret_tensor(buf6, (1, 3136, 32), (100352, 32, 1), 0); del buf6  # reuse
            buf37 = empty_strided_cuda((1, 3136, 32), (100352, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x, x_1, x_2, x_3, x_10, x_12, x_20, x_22, x_23], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_7.run(buf33, arg16_1, buf24, arg24_1, buf32, arg25_1, arg26_1, buf37, 3136, 32, stream=raw_stream0)
            del arg16_1
            del arg24_1
            del arg25_1
            del arg26_1
            del buf24
            assert_size_stride(arg29_1, (32, 32, 8, 8), (2048, 64, 8, 1), 'input')
            buf38 = empty_strided_cuda((32, 32, 8, 8), (2048, 1, 256, 32), torch.float32)
            # Topologically Sorted Source Nodes: [permute_6, x_24, conv2d_3], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_3.run(arg29_1, buf38, 1024, 64, stream=raw_stream0)
            del arg29_1
            # Topologically Sorted Source Nodes: [permute_6, x_24, conv2d_3], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf39 = extern_kernels.convolution(reinterpret_tensor(buf37, (1, 32, 56, 56), (32, 1, 1792, 32), 0), buf38, stride=(8, 8), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf39, (1, 32, 7, 7), (1568, 1, 224, 32), torch.float32, 'torch.ops.aten.convolution.default')
            del buf38
            assert_size_stride_grouped((arg30_1, arg31_1, arg32_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf43 = reinterpret_tensor(buf39, (1, 49, 32), (1568, 32, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [permute_6, x_24, conv2d_3, reshape_8, x_25, x_26], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_4.run(buf43, arg30_1, arg31_1, arg32_1, 49, 32, stream=raw_stream0)
            del arg30_1
            del arg31_1
            del arg32_1
            assert_size_stride_grouped((arg34_1, arg33_1), ((64, ), (64, 32)), ((1, ), (32, 1)), 'input')
            buf44 = empty_strided_cuda((49, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_6, x_24, conv2d_3, reshape_8, x_25, x_26, linear_6], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg34_1, reinterpret_tensor(buf43, (49, 32), (32, 1), 0), reinterpret_tensor(arg33_1, (32, 64), (1, 32), 0), alpha=1, beta=1, out=buf44)
            del arg33_1
            del arg34_1
            del buf43
            assert_size_stride_grouped((arg28_1, arg27_1), ((32, ), (32, 32)), ((1, ), (32, 1)), 'input')
            buf45 = buf32; del buf32  # reuse
            # Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg28_1, reinterpret_tensor(buf37, (3136, 32), (32, 1), 0), reinterpret_tensor(arg27_1, (32, 32), (1, 32), 0), alpha=1, beta=1, out=buf45)
            del arg27_1
            del arg28_1
            del buf37
            # Topologically Sorted Source Nodes: [linear_6, reshape_9, kv_1, unbind_1, linear_5, reshape_6, q_1, x_27], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf46 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf45, (1, 1, 3136, 32), (100352, 32, 32, 1), 0), reinterpret_tensor(buf44, (1, 1, 49, 32), (3136, 32, 64, 1), 0), reinterpret_tensor(buf44, (1, 1, 49, 32), (3136, 32, 64, 1), 32), None, False)
            del buf44
            buf47 = buf46[0]
            assert_tensor_metadata(buf47, (1, 1, 3136, 32), (100352, 32, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf47, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf46
            assert_size_stride(arg35_1, (32, 32), (32, 1), 'input')
            buf51 = buf45; del buf45  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, x_28, x_29], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf47, (3136, 32), (32, 1), 0), reinterpret_tensor(arg35_1, (32, 32), (1, 32), 0), out=buf51)
            del arg35_1
            assert_size_stride_grouped((arg36_1, arg37_1, arg38_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf55 = reinterpret_tensor(buf47, (1, 3136, 32), (100352, 32, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [x_29, x_31, x_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_convolution_native_layer_norm_permute_view_5.run(buf33, arg36_1, buf51, arg37_1, arg38_1, buf55, 3136, 32, stream=raw_stream0)
            del arg37_1
            del arg38_1
            assert_size_stride_grouped((arg40_1, arg39_1), ((256, ), (256, 32)), ((1, ), (32, 1)), 'input')
            buf56 = reinterpret_tensor(buf31, (3136, 256), (256, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [x_29, x_31, x_32, x_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg40_1, reinterpret_tensor(buf55, (3136, 32), (32, 1), 0), reinterpret_tensor(arg39_1, (32, 256), (1, 32), 0), alpha=1, beta=1, out=buf56)
            del arg39_1
            del arg40_1
            del buf55
            assert_size_stride(arg41_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_33, transpose_4, x_34, x_35], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf57 = extern_kernels.convolution(reinterpret_tensor(buf56, (1, 256, 56, 56), (256, 1, 14336, 256), 0), arg41_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=256, bias=None)
            assert_tensor_metadata(buf57, (1, 256, 56, 56), (802816, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg41_1
            assert_size_stride(arg42_1, (256, ), (1, ), 'input')
            buf58 = reinterpret_tensor(buf56, (1, 3136, 256), (802816, 256, 1), 0); del buf56  # reuse
            # Topologically Sorted Source Nodes: [x_33, transpose_4, x_34, x_35, flatten_1, x_36, x_37], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_6.run(buf57, arg42_1, buf58, 256, 3136, stream=raw_stream0)
            del arg42_1
            del buf57
            assert_size_stride(arg43_1, (32, 256), (256, 1), 'input')
            buf59 = empty_strided_cuda((3136, 32), (32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_33, transpose_4, x_34, x_35, flatten_1, x_36, x_37, x_39], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf58, (3136, 256), (256, 1), 0), reinterpret_tensor(arg43_1, (256, 32), (1, 256), 0), out=buf59)
            del arg43_1
            del buf58
            assert_size_stride_grouped((arg44_1, arg45_1, arg46_1), ((32, ), (32, ), (32, )), ((1, ), (1, ), (1, )), 'input')
            buf60 = buf33; del buf33  # reuse
            buf64 = reinterpret_tensor(buf60, (1, 32, 56, 56), (100352, 1, 1792, 32), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [x_29, x_31, x_39, x_41, x_42, reshape_11, permute_9, x_43], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_8.run(buf64, arg36_1, buf51, arg44_1, buf59, arg45_1, arg46_1, 3136, 32, stream=raw_stream0)
            del arg36_1
            del arg44_1
            del arg45_1
            del arg46_1
            del buf51
            del buf59
            assert_size_stride(arg47_1, (64, 32, 3, 3), (288, 9, 3, 1), 'input')
            buf65 = empty_strided_cuda((64, 32, 3, 3), (288, 1, 96, 32), torch.float32)
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_convolution_native_layer_norm_permute_view_9.run(arg47_1, buf65, 2048, 9, stream=raw_stream0)
            del arg47_1
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            buf66 = extern_kernels.convolution(buf64, buf65, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf66, (1, 64, 28, 28), (50176, 1, 1792, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf64
            del buf65
            assert_size_stride_grouped((arg48_1, arg49_1, arg50_1, arg51_1, arg52_1), ((64, ), (64, ), (64, ), (64, ), (64, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf70 = reinterpret_tensor(buf66, (1, 28, 28, 64), (50176, 1792, 64, 1), 0); del buf66  # reuse
            buf74 = empty_strided_cuda((1, 784, 64), (50176, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_48], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_clone_convolution_native_layer_norm_permute_view_10.run(buf70, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, buf74, 784, 64, stream=raw_stream0)
            del arg48_1
            del arg49_1
            del arg50_1
            del arg51_1
            del arg52_1
            assert_size_stride(arg55_1, (64, 64, 4, 4), (1024, 16, 4, 1), 'input')
            buf75 = empty_strided_cuda((64, 64, 4, 4), (1024, 1, 256, 64), torch.float32)
            # Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_11.run(arg55_1, buf75, 4096, 16, stream=raw_stream0)
            del arg55_1
            # Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf76 = extern_kernels.convolution(reinterpret_tensor(buf74, (1, 64, 28, 28), (64, 1, 1792, 64), 0), buf75, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf76, (1, 64, 7, 7), (3136, 1, 448, 64), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((arg56_1, arg57_1, arg58_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf80 = reinterpret_tensor(buf76, (1, 49, 64), (3136, 64, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6, reshape_15, x_50, x_51], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_12.run(buf80, arg56_1, arg57_1, arg58_1, 49, 64, stream=raw_stream0)
            del arg56_1
            del arg57_1
            del arg58_1
            assert_size_stride_grouped((arg60_1, arg59_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
            buf81 = empty_strided_cuda((49, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_12, x_49, conv2d_6, reshape_15, x_50, x_51, linear_11], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg60_1, reinterpret_tensor(buf80, (49, 64), (64, 1), 0), reinterpret_tensor(arg59_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf81)
            del arg59_1
            del arg60_1
            del buf80
            assert_size_stride_grouped((arg54_1, arg53_1), ((64, ), (64, 64)), ((1, ), (64, 1)), 'input')
            buf82 = empty_strided_cuda((784, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_10], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg54_1, reinterpret_tensor(buf74, (784, 64), (64, 1), 0), reinterpret_tensor(arg53_1, (64, 64), (1, 64), 0), alpha=1, beta=1, out=buf82)
            del arg53_1
            del arg54_1
            # Topologically Sorted Source Nodes: [linear_11, reshape_16, kv_2, unbind_2, linear_10, reshape_13, q_2, x_52], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf83 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf82, (1, 2, 784, 32), (50176, 32, 64, 1), 0), reinterpret_tensor(buf81, (1, 2, 49, 32), (6272, 32, 128, 1), 0), reinterpret_tensor(buf81, (1, 2, 49, 32), (6272, 32, 128, 1), 64), None, False)
            buf84 = buf83[0]
            assert_tensor_metadata(buf84, (1, 2, 784, 32), (50176, 32, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf84, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf83
            assert_size_stride(arg61_1, (64, 64), (64, 1), 'input')
            buf88 = buf82; del buf82  # reuse
            # Topologically Sorted Source Nodes: [transpose_6, x_53, x_54], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf84, (784, 64), (64, 1), 0), reinterpret_tensor(arg61_1, (64, 64), (1, 64), 0), out=buf88)
            del arg61_1
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf92 = reinterpret_tensor(buf84, (1, 784, 64), (50176, 64, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_54, x_56, x_57], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13.run(buf70, arg62_1, buf88, arg63_1, arg64_1, buf92, 784, 64, stream=raw_stream0)
            del arg63_1
            del arg64_1
            assert_size_stride_grouped((arg66_1, arg65_1), ((512, ), (512, 64)), ((1, ), (64, 1)), 'input')
            buf93 = empty_strided_cuda((784, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_54, x_56, x_57, x_58], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add, aten.t]
            extern_kernels.addmm(arg66_1, reinterpret_tensor(buf92, (784, 64), (64, 1), 0), reinterpret_tensor(arg65_1, (64, 512), (1, 64), 0), alpha=1, beta=1, out=buf93)
            del arg65_1
            del arg66_1
            assert_size_stride(arg67_1, (512, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_58, transpose_7, x_59, x_60], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf94 = extern_kernels.convolution(reinterpret_tensor(buf93, (1, 512, 28, 28), (512, 1, 14336, 512), 0), arg67_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=512, bias=None)
            assert_tensor_metadata(buf94, (1, 512, 28, 28), (401408, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg67_1
            assert_size_stride(arg68_1, (512, ), (1, ), 'input')
            buf95 = reinterpret_tensor(buf93, (1, 784, 512), (401408, 512, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [x_58, transpose_7, x_59, x_60, flatten_2, x_61, x_62], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14.run(buf94, arg68_1, buf95, 512, 784, stream=raw_stream0)
            del arg68_1
            del buf94
            assert_size_stride(arg69_1, (64, 512), (512, 1), 'input')
            buf96 = reinterpret_tensor(buf92, (784, 64), (64, 1), 0); del buf92  # reuse
            # Topologically Sorted Source Nodes: [x_58, transpose_7, x_59, x_60, flatten_2, x_61, x_62, x_64], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf95, (784, 512), (512, 1), 0), reinterpret_tensor(arg69_1, (512, 64), (1, 512), 0), out=buf96)
            del arg69_1
            assert_size_stride_grouped((arg70_1, arg71_1, arg72_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf97 = reinterpret_tensor(buf70, (1, 784, 64), (50176, 64, 1), 0); del buf70  # reuse
            buf101 = buf74; del buf74  # reuse
            # Topologically Sorted Source Nodes: [x_42, reshape_11, permute_9, x_43, x_44, x_45, x_46, x_47, x_54, x_56, x_64, x_66, x_67], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_15.run(buf97, arg62_1, buf88, arg70_1, buf96, arg71_1, arg72_1, buf101, 784, 64, stream=raw_stream0)
            del arg62_1
            del arg70_1
            del arg71_1
            del arg72_1
            del buf88
            assert_size_stride(arg75_1, (64, 64, 4, 4), (1024, 16, 4, 1), 'input')
            buf102 = buf75; del buf75  # reuse
            # Topologically Sorted Source Nodes: [permute_16, x_68, conv2d_8], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_11.run(arg75_1, buf102, 4096, 16, stream=raw_stream0)
            del arg75_1
            # Topologically Sorted Source Nodes: [permute_16, x_68, conv2d_8], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf103 = extern_kernels.convolution(reinterpret_tensor(buf101, (1, 64, 28, 28), (64, 1, 1792, 64), 0), buf102, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf103, (1, 64, 7, 7), (3136, 1, 448, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf102
            assert_size_stride_grouped((arg76_1, arg77_1, arg78_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf107 = reinterpret_tensor(buf103, (1, 49, 64), (3136, 64, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [permute_16, x_68, conv2d_8, reshape_20, x_69, x_70], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_12.run(buf107, arg76_1, arg77_1, arg78_1, 49, 64, stream=raw_stream0)
            del arg76_1
            del arg77_1
            del arg78_1
            assert_size_stride_grouped((arg80_1, arg79_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
            buf108 = buf81; del buf81  # reuse
            # Topologically Sorted Source Nodes: [permute_16, x_68, conv2d_8, reshape_20, x_69, x_70, linear_16], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg80_1, reinterpret_tensor(buf107, (49, 64), (64, 1), 0), reinterpret_tensor(arg79_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf108)
            del arg79_1
            del arg80_1
            del buf107
            assert_size_stride_grouped((arg74_1, arg73_1), ((64, ), (64, 64)), ((1, ), (64, 1)), 'input')
            buf109 = buf96; del buf96  # reuse
            # Topologically Sorted Source Nodes: [linear_15], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg74_1, reinterpret_tensor(buf101, (784, 64), (64, 1), 0), reinterpret_tensor(arg73_1, (64, 64), (1, 64), 0), alpha=1, beta=1, out=buf109)
            del arg73_1
            del arg74_1
            del buf101
            # Topologically Sorted Source Nodes: [linear_16, reshape_21, kv_3, unbind_3, linear_15, reshape_18, q_3, x_71], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf110 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf109, (1, 2, 784, 32), (50176, 32, 64, 1), 0), reinterpret_tensor(buf108, (1, 2, 49, 32), (6272, 32, 128, 1), 0), reinterpret_tensor(buf108, (1, 2, 49, 32), (6272, 32, 128, 1), 64), None, False)
            del buf108
            buf111 = buf110[0]
            assert_tensor_metadata(buf111, (1, 2, 784, 32), (50176, 32, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf111, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf110
            assert_size_stride(arg81_1, (64, 64), (64, 1), 'input')
            buf115 = buf109; del buf109  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, x_72, x_73], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf111, (784, 64), (64, 1), 0), reinterpret_tensor(arg81_1, (64, 64), (1, 64), 0), out=buf115)
            del arg81_1
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf119 = reinterpret_tensor(buf111, (1, 784, 64), (50176, 64, 1), 0); del buf111  # reuse
            # Topologically Sorted Source Nodes: [x_73, x_75, x_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_13.run(buf97, arg82_1, buf115, arg83_1, arg84_1, buf119, 784, 64, stream=raw_stream0)
            del arg83_1
            del arg84_1
            assert_size_stride_grouped((arg86_1, arg85_1), ((512, ), (512, 64)), ((1, ), (64, 1)), 'input')
            buf120 = reinterpret_tensor(buf95, (784, 512), (512, 1), 0); del buf95  # reuse
            # Topologically Sorted Source Nodes: [x_73, x_75, x_76, x_77], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg86_1, reinterpret_tensor(buf119, (784, 64), (64, 1), 0), reinterpret_tensor(arg85_1, (64, 512), (1, 64), 0), alpha=1, beta=1, out=buf120)
            del arg85_1
            del arg86_1
            assert_size_stride(arg87_1, (512, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_77, transpose_10, x_78, x_79], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf121 = extern_kernels.convolution(reinterpret_tensor(buf120, (1, 512, 28, 28), (512, 1, 14336, 512), 0), arg87_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=512, bias=None)
            assert_tensor_metadata(buf121, (1, 512, 28, 28), (401408, 784, 28, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg87_1
            assert_size_stride(arg88_1, (512, ), (1, ), 'input')
            buf122 = reinterpret_tensor(buf120, (1, 784, 512), (401408, 512, 1), 0); del buf120  # reuse
            # Topologically Sorted Source Nodes: [x_77, transpose_10, x_78, x_79, flatten_3, x_80, x_81], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_14.run(buf121, arg88_1, buf122, 512, 784, stream=raw_stream0)
            del arg88_1
            del buf121
            assert_size_stride(arg89_1, (64, 512), (512, 1), 'input')
            buf123 = reinterpret_tensor(buf119, (784, 64), (64, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [x_77, transpose_10, x_78, x_79, flatten_3, x_80, x_81, x_83], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf122, (784, 512), (512, 1), 0), reinterpret_tensor(arg89_1, (512, 64), (1, 512), 0), out=buf123)
            del arg89_1
            del buf122
            assert_size_stride_grouped((arg90_1, arg91_1, arg92_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf124 = buf97; del buf97  # reuse
            buf128 = reinterpret_tensor(buf124, (1, 64, 28, 28), (50176, 1, 1792, 64), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [x_73, x_75, x_83, x_85, x_86, reshape_23, permute_19, x_87], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_16.run(buf128, arg82_1, buf115, arg90_1, buf123, arg91_1, arg92_1, 784, 64, stream=raw_stream0)
            del arg82_1
            del arg90_1
            del arg91_1
            del arg92_1
            del buf115
            del buf123
            assert_size_stride(arg93_1, (160, 64, 3, 3), (576, 9, 3, 1), 'input')
            buf129 = empty_strided_cuda((160, 64, 3, 3), (576, 1, 192, 64), torch.float32)
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_convolution_native_layer_norm_permute_view_17.run(arg93_1, buf129, 10240, 9, stream=raw_stream0)
            del arg93_1
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            buf130 = extern_kernels.convolution(buf128, buf129, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf130, (1, 160, 14, 14), (31360, 1, 2240, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf129
            assert_size_stride_grouped((arg94_1, arg95_1, arg96_1, arg97_1, arg98_1), ((160, ), (160, ), (160, ), (160, ), (160, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf134 = reinterpret_tensor(buf130, (1, 14, 14, 160), (31360, 2240, 160, 1), 0); del buf130  # reuse
            buf138 = empty_strided_cuda((1, 196, 160), (31360, 160, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_92], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_clone_convolution_native_layer_norm_permute_view_18.run(buf134, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, buf138, 196, 160, stream=raw_stream0)
            del arg94_1
            del arg95_1
            del arg96_1
            del arg97_1
            del arg98_1
            assert_size_stride(arg101_1, (160, 160, 2, 2), (640, 4, 2, 1), 'input')
            buf139 = empty_strided_cuda((160, 160, 2, 2), (640, 1, 320, 160), torch.float32)
            # Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_19.run(arg101_1, buf139, 25600, 4, stream=raw_stream0)
            del arg101_1
            # Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf140 = extern_kernels.convolution(reinterpret_tensor(buf138, (1, 160, 14, 14), (160, 1, 2240, 160), 0), buf139, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf140, (1, 160, 7, 7), (7840, 1, 1120, 160), torch.float32, 'torch.ops.aten.convolution.default')
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf144 = reinterpret_tensor(buf140, (1, 49, 160), (7840, 160, 1), 0); del buf140  # reuse
            # Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11, reshape_27, x_94, x_95], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_20.run(buf144, arg102_1, arg103_1, arg104_1, 49, 160, stream=raw_stream0)
            del arg102_1
            del arg103_1
            del arg104_1
            assert_size_stride_grouped((arg106_1, arg105_1), ((320, ), (320, 160)), ((1, ), (160, 1)), 'input')
            buf145 = empty_strided_cuda((49, 320), (320, 1), torch.float32)
            # Topologically Sorted Source Nodes: [permute_22, x_93, conv2d_11, reshape_27, x_94, x_95, linear_21], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg106_1, reinterpret_tensor(buf144, (49, 160), (160, 1), 0), reinterpret_tensor(arg105_1, (160, 320), (1, 160), 0), alpha=1, beta=1, out=buf145)
            del arg105_1
            del arg106_1
            del buf144
            assert_size_stride_grouped((arg100_1, arg99_1), ((160, ), (160, 160)), ((1, ), (160, 1)), 'input')
            buf146 = empty_strided_cuda((196, 160), (160, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_20], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg100_1, reinterpret_tensor(buf138, (196, 160), (160, 1), 0), reinterpret_tensor(arg99_1, (160, 160), (1, 160), 0), alpha=1, beta=1, out=buf146)
            del arg100_1
            del arg99_1
            # Topologically Sorted Source Nodes: [linear_21, reshape_28, kv_4, unbind_4, linear_20, reshape_25, q_4, x_96], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf147 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf146, (1, 5, 196, 32), (31360, 32, 160, 1), 0), reinterpret_tensor(buf145, (1, 5, 49, 32), (15680, 32, 320, 1), 0), reinterpret_tensor(buf145, (1, 5, 49, 32), (15680, 32, 320, 1), 160), None, False)
            buf148 = buf147[0]
            assert_tensor_metadata(buf148, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf148, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf147
            assert_size_stride(arg107_1, (160, 160), (160, 1), 'input')
            buf152 = buf146; del buf146  # reuse
            # Topologically Sorted Source Nodes: [transpose_12, x_97, x_98], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf148, (196, 160), (160, 1), 0), reinterpret_tensor(arg107_1, (160, 160), (1, 160), 0), out=buf152)
            del arg107_1
            assert_size_stride_grouped((arg108_1, arg109_1, arg110_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf156 = reinterpret_tensor(buf148, (1, 196, 160), (31360, 160, 1), 0); del buf148  # reuse
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_98, x_100, x_101], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21.run(buf134, arg108_1, buf152, arg109_1, arg110_1, buf156, 196, 160, stream=raw_stream0)
            del arg109_1
            del arg110_1
            assert_size_stride_grouped((arg112_1, arg111_1), ((640, ), (640, 160)), ((1, ), (160, 1)), 'input')
            buf157 = empty_strided_cuda((196, 640), (640, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_98, x_100, x_101, x_102], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add, aten.t]
            extern_kernels.addmm(arg112_1, reinterpret_tensor(buf156, (196, 160), (160, 1), 0), reinterpret_tensor(arg111_1, (160, 640), (1, 160), 0), alpha=1, beta=1, out=buf157)
            del arg111_1
            del arg112_1
            assert_size_stride(arg113_1, (640, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_102, transpose_13, x_103, x_104], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf158 = extern_kernels.convolution(reinterpret_tensor(buf157, (1, 640, 14, 14), (640, 1, 8960, 640), 0), arg113_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=640, bias=None)
            assert_tensor_metadata(buf158, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg113_1
            assert_size_stride(arg114_1, (640, ), (1, ), 'input')
            buf159 = reinterpret_tensor(buf157, (1, 196, 640), (125440, 640, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [x_102, transpose_13, x_103, x_104, flatten_4, x_105, x_106], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22.run(buf158, arg114_1, buf159, 640, 196, stream=raw_stream0)
            del arg114_1
            del buf158
            assert_size_stride(arg115_1, (160, 640), (640, 1), 'input')
            buf160 = reinterpret_tensor(buf156, (196, 160), (160, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [x_102, transpose_13, x_103, x_104, flatten_4, x_105, x_106, x_108], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf159, (196, 640), (640, 1), 0), reinterpret_tensor(arg115_1, (640, 160), (1, 640), 0), out=buf160)
            del arg115_1
            assert_size_stride_grouped((arg116_1, arg117_1, arg118_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf161 = reinterpret_tensor(buf134, (1, 196, 160), (31360, 160, 1), 0); del buf134  # reuse
            buf165 = buf138; del buf138  # reuse
            # Topologically Sorted Source Nodes: [x_86, reshape_23, permute_19, x_87, x_88, x_89, x_90, x_91, x_98, x_100, x_108, x_110, x_111], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_23.run(buf161, arg108_1, buf152, arg116_1, buf160, arg117_1, arg118_1, buf165, 196, 160, stream=raw_stream0)
            del arg108_1
            del arg116_1
            del arg117_1
            del arg118_1
            del buf152
            assert_size_stride(arg121_1, (160, 160, 2, 2), (640, 4, 2, 1), 'input')
            buf166 = buf139; del buf139  # reuse
            # Topologically Sorted Source Nodes: [permute_26, x_112, conv2d_13], Original ATen: [aten.permute, aten.view, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_permute_view_19.run(arg121_1, buf166, 25600, 4, stream=raw_stream0)
            del arg121_1
            # Topologically Sorted Source Nodes: [permute_26, x_112, conv2d_13], Original ATen: [aten.permute, aten.view, aten.convolution]
            buf167 = extern_kernels.convolution(reinterpret_tensor(buf165, (1, 160, 14, 14), (160, 1, 2240, 160), 0), buf166, stride=(2, 2), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf167, (1, 160, 7, 7), (7840, 1, 1120, 160), torch.float32, 'torch.ops.aten.convolution.default')
            del buf166
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf171 = reinterpret_tensor(buf167, (1, 49, 160), (7840, 160, 1), 0); del buf167  # reuse
            # Topologically Sorted Source Nodes: [permute_26, x_112, conv2d_13, reshape_32, x_113, x_114], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_convolution_native_layer_norm_permute_view_20.run(buf171, arg122_1, arg123_1, arg124_1, 49, 160, stream=raw_stream0)
            del arg122_1
            del arg123_1
            del arg124_1
            assert_size_stride_grouped((arg126_1, arg125_1), ((320, ), (320, 160)), ((1, ), (160, 1)), 'input')
            buf172 = buf145; del buf145  # reuse
            # Topologically Sorted Source Nodes: [permute_26, x_112, conv2d_13, reshape_32, x_113, x_114, linear_26], Original ATen: [aten.permute, aten.view, aten.convolution, aten.native_layer_norm, aten.t, aten.addmm]
            extern_kernels.addmm(arg126_1, reinterpret_tensor(buf171, (49, 160), (160, 1), 0), reinterpret_tensor(arg125_1, (160, 320), (1, 160), 0), alpha=1, beta=1, out=buf172)
            del arg125_1
            del arg126_1
            del buf171
            assert_size_stride_grouped((arg120_1, arg119_1), ((160, ), (160, 160)), ((1, ), (160, 1)), 'input')
            buf173 = buf160; del buf160  # reuse
            # Topologically Sorted Source Nodes: [linear_25], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg120_1, reinterpret_tensor(buf165, (196, 160), (160, 1), 0), reinterpret_tensor(arg119_1, (160, 160), (1, 160), 0), alpha=1, beta=1, out=buf173)
            del arg119_1
            del arg120_1
            del buf165
            # Topologically Sorted Source Nodes: [linear_26, reshape_33, kv_5, unbind_5, linear_25, reshape_30, q_5, x_115], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf174 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf173, (1, 5, 196, 32), (31360, 32, 160, 1), 0), reinterpret_tensor(buf172, (1, 5, 49, 32), (15680, 32, 320, 1), 0), reinterpret_tensor(buf172, (1, 5, 49, 32), (15680, 32, 320, 1), 160), None, False)
            del buf172
            buf175 = buf174[0]
            assert_tensor_metadata(buf175, (1, 5, 196, 32), (31360, 32, 160, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf175, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf174
            assert_size_stride(arg127_1, (160, 160), (160, 1), 'input')
            buf179 = buf173; del buf173  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, x_116, x_117], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf175, (196, 160), (160, 1), 0), reinterpret_tensor(arg127_1, (160, 160), (1, 160), 0), out=buf179)
            del arg127_1
            assert_size_stride_grouped((arg128_1, arg129_1, arg130_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf183 = reinterpret_tensor(buf175, (1, 196, 160), (31360, 160, 1), 0); del buf175  # reuse
            # Topologically Sorted Source Nodes: [x_117, x_119, x_120], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_21.run(buf161, arg128_1, buf179, arg129_1, arg130_1, buf183, 196, 160, stream=raw_stream0)
            del arg129_1
            del arg130_1
            assert_size_stride_grouped((arg132_1, arg131_1), ((640, ), (640, 160)), ((1, ), (160, 1)), 'input')
            buf184 = reinterpret_tensor(buf159, (196, 640), (640, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [x_117, x_119, x_120, x_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg132_1, reinterpret_tensor(buf183, (196, 160), (160, 1), 0), reinterpret_tensor(arg131_1, (160, 640), (1, 160), 0), alpha=1, beta=1, out=buf184)
            del arg131_1
            del arg132_1
            assert_size_stride(arg133_1, (640, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_121, transpose_16, x_122, x_123], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf185 = extern_kernels.convolution(reinterpret_tensor(buf184, (1, 640, 14, 14), (640, 1, 8960, 640), 0), arg133_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=640, bias=None)
            assert_tensor_metadata(buf185, (1, 640, 14, 14), (125440, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg133_1
            assert_size_stride(arg134_1, (640, ), (1, ), 'input')
            buf186 = reinterpret_tensor(buf184, (1, 196, 640), (125440, 640, 1), 0); del buf184  # reuse
            # Topologically Sorted Source Nodes: [x_121, transpose_16, x_122, x_123, flatten_5, x_124, x_125], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_22.run(buf185, arg134_1, buf186, 640, 196, stream=raw_stream0)
            del arg134_1
            del buf185
            assert_size_stride(arg135_1, (160, 640), (640, 1), 'input')
            buf187 = reinterpret_tensor(buf183, (196, 160), (160, 1), 0); del buf183  # reuse
            # Topologically Sorted Source Nodes: [x_121, transpose_16, x_122, x_123, flatten_5, x_124, x_125, x_127], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf186, (196, 640), (640, 1), 0), reinterpret_tensor(arg135_1, (640, 160), (1, 640), 0), out=buf187)
            del arg135_1
            del buf186
            assert_size_stride_grouped((arg136_1, arg137_1, arg138_1), ((160, ), (160, ), (160, )), ((1, ), (1, ), (1, )), 'input')
            buf188 = buf161; del buf161  # reuse
            buf192 = reinterpret_tensor(buf188, (1, 160, 14, 14), (31360, 1, 2240, 160), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [x_117, x_119, x_127, x_129, x_130, reshape_35, permute_29, x_131], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24.run(buf192, arg128_1, buf179, arg136_1, buf187, arg137_1, arg138_1, 196, 160, stream=raw_stream0)
            del arg128_1
            del arg136_1
            del arg137_1
            del arg138_1
            del buf179
            del buf187
            assert_size_stride(arg139_1, (256, 160, 3, 3), (1440, 9, 3, 1), 'input')
            buf193 = empty_strided_cuda((256, 160, 3, 3), (1440, 1, 480, 160), torch.float32)
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_convolution_native_layer_norm_permute_view_25.run(arg139_1, buf193, 40960, 9, stream=raw_stream0)
            del arg139_1
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            buf194 = extern_kernels.convolution(buf192, buf193, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf194, (1, 256, 7, 7), (12544, 1, 1792, 256), torch.float32, 'torch.ops.aten.convolution.default')
            del buf192
            del buf193
            assert_size_stride_grouped((arg140_1, arg141_1, arg142_1, arg143_1, arg144_1), ((256, ), (256, ), (256, ), (256, ), (256, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf198 = reinterpret_tensor(buf194, (1, 7, 7, 256), (12544, 1792, 256, 1), 0); del buf194  # reuse
            buf202 = empty_strided_cuda((1, 49, 256), (12544, 256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_136], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_clone_convolution_native_layer_norm_permute_view_26.run(buf198, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, buf202, 49, 256, stream=raw_stream0)
            del arg140_1
            del arg141_1
            del arg142_1
            del arg143_1
            del arg144_1
            assert_size_stride_grouped((arg148_1, arg147_1), ((512, ), (512, 256)), ((1, ), (256, 1)), 'input')
            buf203 = empty_strided_cuda((49, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_31], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg148_1, reinterpret_tensor(buf202, (49, 256), (256, 1), 0), reinterpret_tensor(arg147_1, (256, 512), (1, 256), 0), alpha=1, beta=1, out=buf203)
            del arg147_1
            del arg148_1
            assert_size_stride_grouped((arg146_1, arg145_1), ((256, ), (256, 256)), ((1, ), (256, 1)), 'input')
            buf204 = empty_strided_cuda((49, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_30], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg146_1, reinterpret_tensor(buf202, (49, 256), (256, 1), 0), reinterpret_tensor(arg145_1, (256, 256), (1, 256), 0), alpha=1, beta=1, out=buf204)
            del arg145_1
            del arg146_1
            # Topologically Sorted Source Nodes: [linear_31, reshape_38, kv_6, unbind_6, linear_30, reshape_37, q_6, x_137], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf205 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf204, (1, 8, 49, 32), (12544, 32, 256, 1), 0), reinterpret_tensor(buf203, (1, 8, 49, 32), (25088, 32, 512, 1), 0), reinterpret_tensor(buf203, (1, 8, 49, 32), (25088, 32, 512, 1), 256), None, False)
            buf206 = buf205[0]
            assert_tensor_metadata(buf206, (1, 8, 49, 32), (12544, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf206, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf205
            assert_size_stride(arg149_1, (256, 256), (256, 1), 'input')
            buf210 = buf204; del buf204  # reuse
            # Topologically Sorted Source Nodes: [transpose_18, x_138, x_139], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf206, (49, 256), (256, 1), 0), reinterpret_tensor(arg149_1, (256, 256), (1, 256), 0), out=buf210)
            del arg149_1
            assert_size_stride_grouped((arg150_1, arg151_1, arg152_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf214 = reinterpret_tensor(buf206, (1, 49, 256), (12544, 256, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_139, x_141, x_142], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27.run(buf198, arg150_1, buf210, arg151_1, arg152_1, buf214, 49, 256, stream=raw_stream0)
            del arg151_1
            del arg152_1
            assert_size_stride_grouped((arg154_1, arg153_1), ((1024, ), (1024, 256)), ((1, ), (256, 1)), 'input')
            buf215 = reinterpret_tensor(buf128, (49, 1024), (1024, 1), 0); del buf128  # reuse
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_139, x_141, x_142, x_143], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add, aten.t]
            extern_kernels.addmm(arg154_1, reinterpret_tensor(buf214, (49, 256), (256, 1), 0), reinterpret_tensor(arg153_1, (256, 1024), (1, 256), 0), alpha=1, beta=1, out=buf215)
            del arg153_1
            del arg154_1
            assert_size_stride(arg155_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_143, transpose_19, x_144, x_145], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf216 = extern_kernels.convolution(reinterpret_tensor(buf215, (1, 1024, 7, 7), (1024, 1, 7168, 1024), 0), arg155_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf216, (1, 1024, 7, 7), (50176, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg155_1
            assert_size_stride(arg156_1, (1024, ), (1, ), 'input')
            buf217 = reinterpret_tensor(buf215, (1, 49, 1024), (50176, 1024, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [x_143, transpose_19, x_144, x_145, flatten_6, x_146, x_147], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28.run(buf216, arg156_1, buf217, 1024, 49, stream=raw_stream0)
            del arg156_1
            del buf216
            assert_size_stride(arg157_1, (256, 1024), (1024, 1), 'input')
            buf218 = reinterpret_tensor(buf214, (49, 256), (256, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [x_143, transpose_19, x_144, x_145, flatten_6, x_146, x_147, x_149], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf217, (49, 1024), (1024, 1), 0), reinterpret_tensor(arg157_1, (1024, 256), (1, 1024), 0), out=buf218)
            del arg157_1
            assert_size_stride_grouped((arg158_1, arg159_1, arg160_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf219 = reinterpret_tensor(buf198, (1, 49, 256), (12544, 256, 1), 0); del buf198  # reuse
            buf223 = buf202; del buf202  # reuse
            # Topologically Sorted Source Nodes: [x_130, reshape_35, permute_29, x_131, x_132, x_133, x_134, x_135, x_139, x_141, x_149, x_151, x_152], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.convolution, aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_29.run(buf219, arg150_1, buf210, arg158_1, buf218, arg159_1, arg160_1, buf223, 49, 256, stream=raw_stream0)
            del arg150_1
            del arg158_1
            del arg159_1
            del arg160_1
            del buf210
            assert_size_stride_grouped((arg164_1, arg163_1), ((512, ), (512, 256)), ((1, ), (256, 1)), 'input')
            buf224 = buf203; del buf203  # reuse
            # Topologically Sorted Source Nodes: [linear_36], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg164_1, reinterpret_tensor(buf223, (49, 256), (256, 1), 0), reinterpret_tensor(arg163_1, (256, 512), (1, 256), 0), alpha=1, beta=1, out=buf224)
            del arg163_1
            del arg164_1
            assert_size_stride_grouped((arg162_1, arg161_1), ((256, ), (256, 256)), ((1, ), (256, 1)), 'input')
            buf225 = buf218; del buf218  # reuse
            # Topologically Sorted Source Nodes: [linear_35], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg162_1, reinterpret_tensor(buf223, (49, 256), (256, 1), 0), reinterpret_tensor(arg161_1, (256, 256), (1, 256), 0), alpha=1, beta=1, out=buf225)
            del arg161_1
            del arg162_1
            del buf223
            # Topologically Sorted Source Nodes: [linear_36, reshape_41, kv_7, unbind_7, linear_35, reshape_40, q_7, x_153], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf226 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf225, (1, 8, 49, 32), (12544, 32, 256, 1), 0), reinterpret_tensor(buf224, (1, 8, 49, 32), (25088, 32, 512, 1), 0), reinterpret_tensor(buf224, (1, 8, 49, 32), (25088, 32, 512, 1), 256), None, False)
            del buf224
            buf227 = buf226[0]
            assert_tensor_metadata(buf227, (1, 8, 49, 32), (12544, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf227, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf226
            assert_size_stride(arg165_1, (256, 256), (256, 1), 'input')
            buf231 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [transpose_21, x_154, x_155], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf227, (49, 256), (256, 1), 0), reinterpret_tensor(arg165_1, (256, 256), (1, 256), 0), out=buf231)
            del arg165_1
            assert_size_stride_grouped((arg166_1, arg167_1, arg168_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf235 = reinterpret_tensor(buf227, (1, 49, 256), (12544, 256, 1), 0); del buf227  # reuse
            # Topologically Sorted Source Nodes: [x_155, x_157, x_158], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_convolution_native_layer_norm_permute_view_27.run(buf219, arg166_1, buf231, arg167_1, arg168_1, buf235, 49, 256, stream=raw_stream0)
            del arg167_1
            del arg168_1
            assert_size_stride_grouped((arg170_1, arg169_1), ((1024, ), (1024, 256)), ((1, ), (256, 1)), 'input')
            buf236 = reinterpret_tensor(buf217, (49, 1024), (1024, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [x_155, x_157, x_158, x_159], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg170_1, reinterpret_tensor(buf235, (49, 256), (256, 1), 0), reinterpret_tensor(arg169_1, (256, 1024), (1, 256), 0), alpha=1, beta=1, out=buf236)
            del arg169_1
            del arg170_1
            assert_size_stride(arg171_1, (1024, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_159, transpose_22, x_160, x_161], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution]
            buf237 = extern_kernels.convolution(reinterpret_tensor(buf236, (1, 1024, 7, 7), (1024, 1, 7168, 1024), 0), arg171_1, stride=(1, 1), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1024, bias=None)
            assert_tensor_metadata(buf237, (1, 1024, 7, 7), (50176, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg171_1
            assert_size_stride(arg172_1, (1024, ), (1, ), 'input')
            buf238 = reinterpret_tensor(buf236, (1, 49, 1024), (50176, 1024, 1), 0); del buf236  # reuse
            # Topologically Sorted Source Nodes: [x_159, transpose_22, x_160, x_161, flatten_7, x_162, x_163], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_convolution_gelu_transpose_view_28.run(buf237, arg172_1, buf238, 1024, 49, stream=raw_stream0)
            del arg172_1
            del buf237
            assert_size_stride(arg173_1, (256, 1024), (1024, 1), 'input')
            buf239 = reinterpret_tensor(buf235, (49, 256), (256, 1), 0); del buf235  # reuse
            # Topologically Sorted Source Nodes: [x_159, transpose_22, x_160, x_161, flatten_7, x_162, x_163, x_165], Original ATen: [aten._unsafe_view, aten.transpose, aten.view, aten.convolution, aten.gelu, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf238, (49, 1024), (1024, 1), 0), reinterpret_tensor(arg173_1, (1024, 256), (1, 1024), 0), out=buf239)
            del arg173_1
            del buf238
            assert_size_stride(arg174_1, (256, ), (1, ), 'input')
            buf240 = buf219; del buf219  # reuse
            buf241 = empty_strided_cuda((1, 49, 1), (49, 1, 49), torch.float32)
            buf242 = empty_strided_cuda((1, 49, 1), (49, 1, 49), torch.float32)
            # Topologically Sorted Source Nodes: [x_155, x_157, x_165, x_167, x_168], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_30.run(buf240, arg166_1, buf231, arg174_1, buf239, buf241, buf242, 49, 256, stream=raw_stream0)
            del arg166_1
            del arg174_1
            del buf231
            del buf239
            assert_size_stride_grouped((arg175_1, arg176_1), ((256, ), (256, )), ((1, ), (1, )), 'input')
            buf244 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            buf245 = buf244; del buf244  # reuse
            # Topologically Sorted Source Nodes: [x_168, reshape_43, permute_35, x_169, x_170], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_clone_mean_native_layer_norm_permute_view_31.run(buf245, buf240, buf241, buf242, arg175_1, arg176_1, 256, 49, stream=raw_stream0)
            del arg175_1
            del arg176_1
            del buf240
            del buf241
            del buf242
            assert_size_stride_grouped((arg178_1, arg177_1), ((1000, ), (1000, 256)), ((1, ), (256, 1)), 'input')
            buf246 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_168, reshape_43, permute_35, x_169, x_170, x_172], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.mean, aten.t, aten.addmm]
            extern_kernels.addmm(arg178_1, buf245, reinterpret_tensor(arg177_1, (256, 1000), (1, 256), 0), alpha=1, beta=1, out=buf246)
            del arg177_1
            del arg178_1
            del buf245
        return (buf246, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((32, 3, 7, 7), (147, 49, 7, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((32, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((32, 32, 8, 8), (2048, 64, 8, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((64, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((32, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((256, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((32, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((32, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((32, 32, 8, 8), (2048, 64, 8, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((64, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((32, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((256, 32), (32, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((32, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((64, 32, 3, 3), (288, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((64, 64, 4, 4), (1024, 16, 4, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((512, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((512, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((64, 64, 4, 4), (1024, 16, 4, 1), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((512, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((512, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((64, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((160, 64, 3, 3), (576, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((160, 160, 2, 2), (640, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((320, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((640, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((160, 160, 2, 2), (640, 4, 2, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((320, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((320, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((160, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((640, 160), (160, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((640, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((640, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((160, 640), (640, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((160, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((256, 160, 3, 3), (1440, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((512, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((512, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((1024, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg172_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((1000, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

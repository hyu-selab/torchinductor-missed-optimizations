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
#   %convolution : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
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


# kernel path: /workspace/work/survey/cache/x2/cx2w3nkawz7xa2iexh4grth3rfd6f3g776ro74c6kkcvyr3mkbur.py
# Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   x => convolution
# Graph fragment:
#   %arg0_1 : Tensor "f32[64, 3, 16, 16][768, 256, 16, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %convolution : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   return %buf1
triton_poi_fused_convolution_1 = async_compile.triton('triton_poi_fused_convolution_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 256, 'x': 256}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 393216, 'x': 196608}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_convolution_1(in_ptr0, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 192
    xnumel = 256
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
    tmp0 = tl.load(in_ptr0 + (x2 + 256*y3), xmask & ymask)
    tl.store(out_ptr0 + (y0 + 3*x2 + 768*y1), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/hf/chfxf2ipdnhava5aw4keopnyyu5y55bi244zindudzrxkbsqvtvx.py
# Topologically Sorted Source Nodes: [cls_tokens, x, add, flatten, x_2, x_3, layer_norm], Original ATen: [aten.expand, aten.convolution, aten.add, aten.view, aten.transpose, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   cls_tokens => expand
#   flatten => view
#   layer_norm => add_1, add_2, mul, mul_1, rsqrt, sub, var_mean
#   x => convolution
#   x_2 => permute
#   x_3 => cat
# Graph fragment:
#   %arg4_1 : Tensor "f32[1, 1, 64][64, 64, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %buf2 : Tensor "f32[1, 64, 27, 27][46656, 1, 1728, 64]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %getitem_1 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf4 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=buf4]
#   %arg5_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %mul_1 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=mul_1]
#   %arg6_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %expand : Tensor "f32[1, 1, 64][64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg4_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution, %arg3_1), kwargs = {})
#   %view : Tensor "f32[1, 64, 729][46656, 729, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add, [1, 64, 729]), kwargs = {})
#   %permute : Tensor "f32[1, 729, 64][46656, 1, 729]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_1,), kwargs = {})
#   %mul : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg5_1), kwargs = {})
#   %add_2 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg6_1), kwargs = {})
#   return %getitem_1,%buf4,%mul_1,%add_2
triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2 = async_compile.triton('triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 561408}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 730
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
    x0 = xindex
    r0_1 = r0_index
    tmp41 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp43 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 730, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (r0_1 + 64*((((-1) + x0) % 729))), tmp8 & xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.load(in_ptr3 + (729*r0_1 + ((((-1) + x0) % 729))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp8, tmp15, tmp16)
    tmp18 = tl.where(tmp6, tmp7, tmp17)
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(xmask, tmp19, 0)
    tmp22 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp27 = (tmp25 / tmp26)
    tmp28 = tmp19 - tmp27
    tmp29 = tmp28 * tmp28
    tmp30 = tl.broadcast_to(tmp29, [XBLOCK, R0_BLOCK])
    tmp32 = tl.where(xmask, tmp30, 0)
    tmp33 = tl.sum(tmp32, 1)[:, None].to(tl.float32)
    tmp34 = tmp18 - tmp27
    tmp35 = tl.full([1, 1], 64.0, tl.float32)
    tmp36 = (tmp33 / tmp35)
    tmp37 = tl.full([1, 1], 1e-06, tl.float32)
    tmp38 = tmp36 + tmp37
    tmp39 = libdevice.rsqrt(tmp38)
    tmp40 = tmp34 * tmp39
    tmp42 = tmp40 * tmp41
    tmp44 = tmp42 + tmp43
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp44, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3q/c3qgcqnugzxhbfdrcaqmunas7c2z7k7xggnzyccxi53g4wippdb2.py
# Topologically Sorted Source Nodes: [cls_tokens, x, add, flatten, x_2, x_3, x_6, x_8, layer_norm_1], Original ATen: [aten.expand, aten.convolution, aten.add, aten.view, aten.transpose, aten.cat, aten.addmm, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   add => add
#   cls_tokens => expand
#   flatten => view
#   layer_norm_1 => add_4, add_5, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   x => convolution
#   x_2 => permute
#   x_3 => cat
#   x_6 => add_tensor_35, view_6
#   x_8 => add_3
# Graph fragment:
#   %arg4_1 : Tensor "f32[1, 1, 64][64, 64, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %buf2 : Tensor "f32[1, 64, 27, 27][46656, 1, 1728, 64]cuda:0" = PlaceHolder[target=buf2]
#   %arg1_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %arg3_1 : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg10_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %mm_default_35 : Tensor "f32[730, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %add_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=add_3]
#   %getitem_10 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf17 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=buf17]
#   %arg11_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg12_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %expand : Tensor "f32[1, 1, 64][64, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg4_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %add : Tensor "f32[1, 64, 27, 27][46656, 729, 27, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%convolution, %arg3_1), kwargs = {})
#   %view : Tensor "f32[1, 64, 729][46656, 729, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add, [1, 64, 729]), kwargs = {})
#   %permute : Tensor "f32[1, 729, 64][46656, 1, 729]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %add_tensor_35 : Tensor "f32[730, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mm_default_35), kwargs = {})
#   %view_6 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [1, 730, 64]), kwargs = {})
#   %add_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %view_6), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_3, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_3, %getitem_10), kwargs = {})
#   %add_4 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg11_1), kwargs = {})
#   %add_5 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg12_1), kwargs = {})
#   return %add_3,%getitem_10,%buf17,%add_5
triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1122304}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 730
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
    x0 = xindex
    r0_1 = r0_index
    tmp19 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp20 = tl.load(in_out_ptr0 + (r0_1 + 64*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp45 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp47 = tl.load(in_ptr6 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 730, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (r0_1 + 64*((((-1) + x0) % 729))), tmp8 & xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.load(in_ptr3 + (729*r0_1 + ((((-1) + x0) % 729))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp15 = tmp13 + tmp14
    tmp16 = tl.full(tmp15.shape, 0.0, tmp15.dtype)
    tmp17 = tl.where(tmp8, tmp15, tmp16)
    tmp18 = tl.where(tmp6, tmp7, tmp17)
    tmp21 = tmp19 + tmp20
    tmp22 = tmp18 + tmp21
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(xmask, tmp23, 0)
    tmp26 = tl.broadcast_to(tmp23, [XBLOCK, R0_BLOCK])
    tmp28 = tl.where(xmask, tmp26, 0)
    tmp29 = tl.sum(tmp28, 1)[:, None].to(tl.float32)
    tmp30 = (tl.full([1, 1], 64, tl.int32)).to(tl.float32)
    tmp31 = (tmp29 / tmp30)
    tmp32 = tmp23 - tmp31
    tmp33 = tmp32 * tmp32
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
    tmp36 = tl.where(xmask, tmp34, 0)
    tmp37 = tl.sum(tmp36, 1)[:, None].to(tl.float32)
    tmp38 = tmp22 - tmp31
    tmp39 = tl.full([1, 1], 64.0, tl.float32)
    tmp40 = (tmp37 / tmp39)
    tmp41 = tl.full([1, 1], 1e-06, tl.float32)
    tmp42 = tmp40 + tmp41
    tmp43 = libdevice.rsqrt(tmp42)
    tmp44 = tmp38 * tmp43
    tmp46 = tmp44 * tmp45
    tmp48 = tmp46 + tmp47
    tl.store(in_out_ptr0 + (r0_1 + 64*x0), tmp22, xmask)
    tl.store(out_ptr2 + (r0_1 + 64*x0), tmp48, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/jw/cjwghz3k2hnmygdmx6lzmpom5hk3kedorxggpobgo74kc2ruf5ej.py
# Topologically Sorted Source Nodes: [x_9, x_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_10 => add_6, erf, mul_4, mul_5, mul_6
#   x_9 => add_tensor_34, view_8
# Graph fragment:
#   %arg14_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %mm_default_34 : Tensor "f32[730, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_tensor_34 : Tensor "f32[730, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, %mm_default_34), kwargs = {})
#   %view_8 : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [1, 730, 256]), kwargs = {})
#   %mul_4 : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_8, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_8, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_6 : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 730, 256][186880, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_6), kwargs = {})
#   return %mul_6
triton_poi_fused__unsafe_view_addmm_gelu_4 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2243584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_4(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 186880
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 256)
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


# kernel path: /workspace/work/survey/cache/dn/cdna2t7rnsekvjxyh3ofw2pjtvnj2vvwoburrpdqoygemuzk3vfi.py
# Topologically Sorted Source Nodes: [x_12, x_14, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_2 => add_8, add_9, mul_7, mul_8, rsqrt_2, sub_2, var_mean_2
#   x_12 => add_tensor_33, view_10
#   x_14 => add_7
# Graph fragment:
#   %add_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=add_3]
#   %arg16_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_33 : Tensor "f32[730, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_33]
#   %getitem_12 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf24 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=buf24]
#   %arg17_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %add_tensor_33 : Tensor "f32[730, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_33), kwargs = {})
#   %view_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_33, [1, 730, 64]), kwargs = {})
#   %add_7 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_10), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_7, %getitem_12), kwargs = {})
#   %add_8 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %mul_7 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_8 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %arg17_1), kwargs = {})
#   %add_9 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %arg18_1), kwargs = {})
#   return %getitem_12,%buf24,%add_9
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 748288}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 730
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


# kernel path: /workspace/work/survey/cache/cp/ccpg7zspcsoig4paarhpjx2rzipyryrmgagcjmr4c55d5oktqkjv.py
# Topologically Sorted Source Nodes: [x_12, x_14, x_17, x_19, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_3 => add_11, add_12, mul_10, mul_9, rsqrt_3, sub_3, var_mean_3
#   x_12 => add_tensor_33, view_10
#   x_14 => add_7
#   x_17 => add_tensor_32, view_16
#   x_19 => add_10
# Graph fragment:
#   %add_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=add_3]
#   %arg16_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_33 : Tensor "f32[730, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_33]
#   %arg22_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %mm_default_32 : Tensor "f32[730, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_32]
#   %add_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=add_10]
#   %getitem_21 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf36 : Tensor "f32[1, 730, 1][730, 1, 730]cuda:0" = PlaceHolder[target=buf36]
#   %arg23_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %add_tensor_33 : Tensor "f32[730, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_33), kwargs = {})
#   %view_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_33, [1, 730, 64]), kwargs = {})
#   %add_7 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_10), kwargs = {})
#   %add_tensor_32 : Tensor "f32[730, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg22_1, %mm_default_32), kwargs = {})
#   %view_16 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_32, [1, 730, 64]), kwargs = {})
#   %add_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %view_16), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_21), kwargs = {})
#   %add_11 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 730, 1][730, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_9 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %arg23_1), kwargs = {})
#   %add_12 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %arg24_1), kwargs = {})
#   return %add_10,%getitem_21,%buf36,%add_12
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1309184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 730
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


# kernel path: /workspace/work/survey/cache/hf/chfhydqvctskmj2kov2gosogpfxpwhyocb6pr3767w3egxbuoylh.py
# Topologically Sorted Source Nodes: [x_23, x_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   x_23 => add_tensor_30, view_20
#   x_25 => add_14
# Graph fragment:
#   %add_10 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0" = PlaceHolder[target=add_10]
#   %arg28_1 : Tensor "f32[64][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %mm_default_30 : Tensor "f32[730, 64][64, 1]cuda:0" = PlaceHolder[target=mm_default_30]
#   %add_tensor_30 : Tensor "f32[730, 64][64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg28_1, %mm_default_30), kwargs = {})
#   %view_20 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_30, [1, 730, 64]), kwargs = {})
#   %add_14 : Tensor "f32[1, 730, 64][46720, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_20), kwargs = {})
#   return %add_14
triton_poi_fused__unsafe_view_add_addmm_7 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_7', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 747776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_7(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 46720
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 64)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2c/c2c53jr4loftsgguw5odxkiynk2m5avp57n5z7qanp5pbbv2howa.py
# Topologically Sorted Source Nodes: [cls_token, x_26, transpose_3, x_27, x_28, flatten_1, x_29, x_30, layer_norm_4], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token => view_23
#   flatten_1 => view_24
#   layer_norm_4 => add_15, add_16, mul_14, mul_15, rsqrt_4, sub_4, var_mean_4
#   transpose_3 => permute_13
#   x_26 => slice_2
#   x_27 => view_21
#   x_28 => convolution_1
#   x_29 => permute_15
#   x_30 => cat_1
# Graph fragment:
#   %addmm_8 : Tensor "f32[1, 128][128, 1]cuda:0" = PlaceHolder[target=addmm_8]
#   %buf44 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0" = PlaceHolder[target=buf44]
#   %arg30_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %getitem_23 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf46 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf46]
#   %arg33_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %view_23 : Tensor "f32[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_8, [1, 1, 128]), kwargs = {})
#   %slice_2 : Tensor "f32[1, 729, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_14, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_13 : Tensor "f32[1, 64, 729][46720, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_2, [0, 2, 1]), kwargs = {})
#   %view_21 : Tensor "f32[1, 64, 27, 27][46720, 1, 1728, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_13, [1, 64, 27, 27]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 128, 14, 14][25088, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_21, %arg29_1, %arg30_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 64), kwargs = {})
#   %view_24 : Tensor "f32[1, 128, 196][25088, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_1, [1, 128, 196]), kwargs = {})
#   %permute_15 : Tensor "f32[1, 196, 128][25088, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 2, 1]), kwargs = {})
#   %cat_1 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %permute_15], 1), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_1, %getitem_23), kwargs = {})
#   %add_15 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-06), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_15,), kwargs = {})
#   %mul_14 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_15 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_14, %arg33_1), kwargs = {})
#   %add_16 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_15, %arg34_1), kwargs = {})
#   return %getitem_23,%buf46,%add_16
triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_8 = async_compile.triton('triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 203776}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 197
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = xindex
    tmp18_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp18_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp18_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp0 = (x0).to(tl.int32)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (x0).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1, 1], 1, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp0 >= tmp5
        tmp9 = tl.full([1, 1], 197, tl.int64)
        tmp10 = tmp0 < tmp9
        tmp11 = tl.load(in_ptr1 + (196*r0_1 + ((((-1) + x0) % 196))), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp11 + tmp12
        tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
        tmp15 = tl.where(tmp8, tmp13, tmp14)
        tmp16 = tl.where(tmp6, tmp7, tmp15)
        tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
        tmp18_mean_next, tmp18_m2_next, tmp18_weight_next = triton_helpers.welford_reduce(
            tmp17, tmp18_mean, tmp18_m2, tmp18_weight, roffset == 0
        )
        tmp18_mean = tl.where(r0_mask & xmask, tmp18_mean_next, tmp18_mean)
        tmp18_m2 = tl.where(r0_mask & xmask, tmp18_m2_next, tmp18_m2)
        tmp18_weight = tl.where(r0_mask & xmask, tmp18_weight_next, tmp18_weight)
    tmp19, tmp20, tmp21 = triton_helpers.welford(tmp18_mean, tmp18_m2, tmp18_weight, 1)
    tmp18 = tmp19[:, None]
    tmp22 = tmp20[:, None]
    tmp23 = tmp21[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp48 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp50 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp24 = (x0).to(tl.int32)
        tmp25 = tl.full([1, 1], 0, tl.int64)
        tmp26 = tmp24 >= tmp25
        tmp27 = (x0).to(tl.int64)
        tmp28 = (tmp27).to(tl.int64)
        tmp29 = tl.full([1, 1], 1, tl.int64)
        tmp30 = tmp28 < tmp29
        tmp31 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp30 & xmask, eviction_policy='evict_last', other=0.0)
        tmp32 = tmp24 >= tmp29
        tmp33 = tl.full([1, 1], 197, tl.int64)
        tmp34 = tmp24 < tmp33
        tmp35 = tl.load(in_ptr1 + (196*r0_1 + ((((-1) + x0) % 196))), r0_mask & tmp32 & xmask, eviction_policy='evict_last', other=0.0)
        tmp36 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), r0_mask & tmp32 & xmask, eviction_policy='evict_last', other=0.0)
        tmp37 = tmp35 + tmp36
        tmp38 = tl.full(tmp37.shape, 0.0, tmp37.dtype)
        tmp39 = tl.where(tmp32, tmp37, tmp38)
        tmp40 = tl.where(tmp30, tmp31, tmp39)
        tmp41 = tmp40 - tmp18
        tmp42 = tl.full([1, 1], 128.0, tl.float32)
        tmp43 = (tmp22 / tmp42)
        tmp44 = tl.full([1, 1], 1e-06, tl.float32)
        tmp45 = tmp43 + tmp44
        tmp46 = libdevice.rsqrt(tmp45)
        tmp47 = tmp41 * tmp46
        tmp49 = tmp47 * tmp48
        tmp51 = tmp49 + tmp50
        tl.store(out_ptr2 + (r0_1 + 128*x0), tmp51, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/xi/cxiihrya3pro4ok526isux47nnmrvypmsxy2rlmtqo5l7v57xrrl.py
# Topologically Sorted Source Nodes: [cls_token, x_26, transpose_3, x_27, x_28, flatten_1, x_29, x_30, x_33, x_35, layer_norm_5], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token => view_23
#   flatten_1 => view_24
#   layer_norm_5 => add_18, add_19, mul_16, mul_17, rsqrt_5, sub_5, var_mean_5
#   transpose_3 => permute_13
#   x_26 => slice_2
#   x_27 => view_21
#   x_28 => convolution_1
#   x_29 => permute_15
#   x_30 => cat_1
#   x_33 => add_tensor_29, view_30
#   x_35 => add_17
# Graph fragment:
#   %addmm_8 : Tensor "f32[1, 128][128, 1]cuda:0" = PlaceHolder[target=addmm_8]
#   %buf44 : Tensor "f32[1, 128, 14, 14][25088, 196, 14, 1]cuda:0" = PlaceHolder[target=buf44]
#   %arg30_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg30_1]
#   %arg38_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg38_1]
#   %mm_default_29 : Tensor "f32[197, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_17 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0" = PlaceHolder[target=add_17]
#   %getitem_32 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_32]
#   %buf58 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf58]
#   %arg39_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg40_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg40_1]
#   %view_23 : Tensor "f32[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_8, [1, 1, 128]), kwargs = {})
#   %slice_2 : Tensor "f32[1, 729, 64][46720, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_14, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_13 : Tensor "f32[1, 64, 729][46720, 1, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_2, [0, 2, 1]), kwargs = {})
#   %view_21 : Tensor "f32[1, 64, 27, 27][46720, 1, 1728, 64]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_13, [1, 64, 27, 27]), kwargs = {})
#   %convolution_1 : Tensor "f32[1, 128, 14, 14][25088, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_21, %arg29_1, %arg30_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 64), kwargs = {})
#   %view_24 : Tensor "f32[1, 128, 196][25088, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_1, [1, 128, 196]), kwargs = {})
#   %permute_15 : Tensor "f32[1, 196, 128][25088, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_24, [0, 2, 1]), kwargs = {})
#   %cat_1 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_23, %permute_15], 1), kwargs = {})
#   %add_tensor_29 : Tensor "f32[197, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg38_1, %mm_default_29), kwargs = {})
#   %view_30 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [1, 197, 128]), kwargs = {})
#   %add_17 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_1, %view_30), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_17, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_5 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_17, %getitem_32), kwargs = {})
#   %add_18 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_31, 1e-06), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %mul_16 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_5), kwargs = {})
#   %mul_17 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_16, %arg39_1), kwargs = {})
#   %add_19 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %arg40_1), kwargs = {})
#   return %add_17,%getitem_32,%buf58,%add_19
triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_9 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_9', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 506880}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    x0 = xindex
    r0_1 = r0_index
    tmp17 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp43 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 197, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (196*r0_1 + ((((-1) + x0) % 196))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp7, tmp15)
    tmp19 = tmp17 + tmp18
    tmp20 = tmp16 + tmp19
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(xmask, tmp21, 0)
    tmp24 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp26 = tl.where(xmask, tmp24, 0)
    tmp27 = tl.sum(tmp26, 1)[:, None].to(tl.float32)
    tmp28 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp29 = (tmp27 / tmp28)
    tmp30 = tmp21 - tmp29
    tmp31 = tmp30 * tmp30
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = tmp20 - tmp29
    tmp37 = tl.full([1, 1], 128.0, tl.float32)
    tmp38 = (tmp35 / tmp37)
    tmp39 = tl.full([1, 1], 1e-06, tl.float32)
    tmp40 = tmp38 + tmp39
    tmp41 = libdevice.rsqrt(tmp40)
    tmp42 = tmp36 * tmp41
    tmp44 = tmp42 * tmp43
    tmp46 = tmp44 + tmp45
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp20, xmask)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp46, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7f/c7fvgxryefhgc3y4sswq6pcyogm4q7vc25nduuj25vl4auasyuj7.py
# Topologically Sorted Source Nodes: [x_36, x_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_36 => add_tensor_28, view_32
#   x_37 => add_20, erf_2, mul_18, mul_19, mul_20
# Graph fragment:
#   %arg42_1 : Tensor "f32[512][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %mm_default_28 : Tensor "f32[197, 512][512, 1]cuda:0" = PlaceHolder[target=mm_default_28]
#   %add_tensor_28 : Tensor "f32[197, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, %mm_default_28), kwargs = {})
#   %view_32 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_28, [1, 197, 512]), kwargs = {})
#   %mul_18 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_32, 0.5), kwargs = {})
#   %mul_19 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_32, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_19,), kwargs = {})
#   %add_20 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_20 : Tensor "f32[1, 197, 512][100864, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %add_20), kwargs = {})
#   return %mul_20
triton_poi_fused__unsafe_view_addmm_gelu_10 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_10', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1212416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_10(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 100864
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 512)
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


# kernel path: /workspace/work/survey/cache/lk/clky5lcpxnbyvpbef3x4jocmisdrhgahzlpy3gx3ej5zxsyig54h.py
# Topologically Sorted Source Nodes: [x_39, x_41, layer_norm_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_6 => add_22, add_23, mul_21, mul_22, rsqrt_6, sub_6, var_mean_6
#   x_39 => add_tensor_27, view_34
#   x_41 => add_21
# Graph fragment:
#   %add_17 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0" = PlaceHolder[target=add_17]
#   %arg44_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %mm_default_27 : Tensor "f32[197, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_27]
#   %getitem_34 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_34]
#   %buf65 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf65]
#   %arg45_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %arg46_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg46_1]
#   %add_tensor_27 : Tensor "f32[197, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg44_1, %mm_default_27), kwargs = {})
#   %view_34 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_27, [1, 197, 128]), kwargs = {})
#   %add_21 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %view_34), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_21, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_6 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_21, %getitem_34), kwargs = {})
#   %add_22 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_33, 1e-06), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_22,), kwargs = {})
#   %mul_21 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_6, %rsqrt_6), kwargs = {})
#   %mul_22 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_21, %arg45_1), kwargs = {})
#   %add_23 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_22, %arg46_1), kwargs = {})
#   return %getitem_34,%buf65,%add_23
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 404992}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp29 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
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
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 128.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp30, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oa/coa5poatq2wmm3h2qnsarq3tx4dmsof25a55xasisz7tv7fbs6wd.py
# Topologically Sorted Source Nodes: [x_39, x_41, x_44, x_46, layer_norm_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_7 => add_25, add_26, mul_23, mul_24, rsqrt_7, sub_7, var_mean_7
#   x_39 => add_tensor_27, view_34
#   x_41 => add_21
#   x_44 => add_tensor_26, view_40
#   x_46 => add_24
# Graph fragment:
#   %add_17 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0" = PlaceHolder[target=add_17]
#   %arg44_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %mm_default_27 : Tensor "f32[197, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_27]
#   %arg50_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %mm_default_26 : Tensor "f32[197, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_26]
#   %add_24 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0" = PlaceHolder[target=add_24]
#   %getitem_43 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_43]
#   %buf77 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf77]
#   %arg51_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %arg52_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg52_1]
#   %add_tensor_27 : Tensor "f32[197, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg44_1, %mm_default_27), kwargs = {})
#   %view_34 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_27, [1, 197, 128]), kwargs = {})
#   %add_21 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %view_34), kwargs = {})
#   %add_tensor_26 : Tensor "f32[197, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg50_1, %mm_default_26), kwargs = {})
#   %view_40 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_26, [1, 197, 128]), kwargs = {})
#   %add_24 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_21, %view_40), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_24, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_24, %getitem_43), kwargs = {})
#   %add_25 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_42, 1e-06), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %mul_23 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_7), kwargs = {})
#   %mul_24 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_23, %arg51_1), kwargs = {})
#   %add_26 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %arg52_1), kwargs = {})
#   return %add_24,%getitem_43,%buf77,%add_26
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 708096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1), None, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), None, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 128.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp8, xmask)
    tl.store(out_ptr2 + (r0_1 + 128*x0), tmp34, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mk/cmkgtvycysqjvx6mvarqrpegarw5fb45aeump2vp2vvkw7g3z5un.py
# Topologically Sorted Source Nodes: [x_94, x_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add]
# Source node to ATen node mapping:
#   x_94 => add_tensor_12, view_84
#   x_96 => add_56
# Graph fragment:
#   %add_52 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0" = PlaceHolder[target=add_52]
#   %arg104_1 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=arg104_1]
#   %mm_default_12 : Tensor "f32[197, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_12]
#   %add_tensor_12 : Tensor "f32[197, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg104_1, %mm_default_12), kwargs = {})
#   %view_84 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_12, [1, 197, 128]), kwargs = {})
#   %add_56 : Tensor "f32[1, 197, 128][25216, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_52, %view_84), kwargs = {})
#   return %add_56
triton_poi_fused__unsafe_view_add_addmm_13 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_13', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_13', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 403968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_13(in_out_ptr0, in_ptr0, in_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 25216
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x2 = xindex
    x0 = (xindex % 128)
    tmp0 = tl.load(in_out_ptr0 + (x2), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x2), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tl.store(in_out_ptr0 + (x2), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sg/csgmubq5vf5cl7xdxbmp6kzxzfhwsh5k2g7nclchyrzfqnqopc3v.py
# Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token_1 => view_87
#   flatten_2 => view_88
#   layer_norm_16 => var_mean_16
#   transpose_11 => permute_52
#   x_100 => permute_54
#   x_101 => cat_2
#   x_97 => slice_4
#   x_98 => view_85
#   x_99 => convolution_2
# Graph fragment:
#   %addmm_33 : Tensor "f32[1, 256][256, 1]cuda:0" = PlaceHolder[target=addmm_33]
#   %buf161 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0" = PlaceHolder[target=buf161]
#   %arg106_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %view_87 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [1, 1, 256]), kwargs = {})
#   %slice_4 : Tensor "f32[1, 196, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_56, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_52 : Tensor "f32[1, 128, 196][25216, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_4, [0, 2, 1]), kwargs = {})
#   %view_85 : Tensor "f32[1, 128, 14, 14][25216, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_52, [1, 128, 14, 14]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_85, %arg105_1, %arg106_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 128), kwargs = {})
#   %view_88 : Tensor "f32[1, 256, 49][12544, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_2, [1, 256, 49]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_88, [0, 2, 1]), kwargs = {})
#   %cat_2 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_87, %permute_54], 1), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_2, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf162,%buf163,%buf164
triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_14 = async_compile.triton('triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_14', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 128, 'r0_': 128},
    reduction_hint=ReductionHint.OUTER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_14', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 3, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 2400, 'r0_': 2048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_14(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 100
    r0_numel = 128
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 50)
    x1 = xindex // 50
    tmp18_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp18_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp18_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (x0).to(tl.int32)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (x0).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1, 1], 1, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tl.load(in_ptr0 + (r0_2 + 128*x1), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp0 >= tmp5
        tmp9 = tl.full([1, 1], 50, tl.int64)
        tmp10 = tmp0 < tmp9
        tmp11 = tl.load(in_ptr1 + (49*r0_2 + 6272*x1 + ((((-1) + x0) % 49))), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_ptr2 + (r0_2 + 128*x1), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp11 + tmp12
        tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
        tmp15 = tl.where(tmp8, tmp13, tmp14)
        tmp16 = tl.where(tmp6, tmp7, tmp15)
        tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
        tmp18_mean_next, tmp18_m2_next, tmp18_weight_next = triton_helpers.welford_reduce(
            tmp17, tmp18_mean, tmp18_m2, tmp18_weight, roffset == 0
        )
        tmp18_mean = tl.where(r0_mask & xmask, tmp18_mean_next, tmp18_mean)
        tmp18_m2 = tl.where(r0_mask & xmask, tmp18_m2_next, tmp18_m2)
        tmp18_weight = tl.where(r0_mask & xmask, tmp18_weight_next, tmp18_weight)
    tmp19, tmp20, tmp21 = triton_helpers.welford(tmp18_mean, tmp18_m2, tmp18_weight, 1)
    tmp18 = tmp19[:, None]
    tmp22 = tmp20[:, None]
    tmp23 = tmp21[:, None]
    tl.store(out_ptr0 + (x3), tmp18, xmask)
    tl.store(out_ptr1 + (x3), tmp22, xmask)
    tl.store(out_ptr2 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/pw/cpw6ozd65fiyjjo3zygl5d5h64xyd42ahx7ofuk3y6zmpbrg2vyb.py
# Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token_1 => view_87
#   flatten_2 => view_88
#   layer_norm_16 => var_mean_16
#   transpose_11 => permute_52
#   x_100 => permute_54
#   x_101 => cat_2
#   x_97 => slice_4
#   x_98 => view_85
#   x_99 => convolution_2
# Graph fragment:
#   %buf162 : Tensor "f32[1, 50, 1, 2][100, 1, 100, 50]cuda:0" = PlaceHolder[target=buf162]
#   %buf163 : Tensor "f32[1, 50, 1, 2][100, 1, 100, 50]cuda:0" = PlaceHolder[target=buf163]
#   %buf164 : Tensor "f32[1, 50, 1, 2][100, 1, 100, 50]cuda:0" = PlaceHolder[target=buf164]
#   %view_87 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [1, 1, 256]), kwargs = {})
#   %slice_4 : Tensor "f32[1, 196, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_56, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_52 : Tensor "f32[1, 128, 196][25216, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_4, [0, 2, 1]), kwargs = {})
#   %view_85 : Tensor "f32[1, 128, 14, 14][25216, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_52, [1, 128, 14, 14]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_85, %arg105_1, %arg106_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 128), kwargs = {})
#   %view_88 : Tensor "f32[1, 256, 49][12544, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_2, [1, 256, 49]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_88, [0, 2, 1]), kwargs = {})
#   %cat_2 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_87, %permute_54], 1), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_2, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_89,%buf166
triton_per_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_15 = async_compile.triton('triton_per_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 64, 'r0_': 2},
    reduction_hint=ReductionHint.OUTER_TINY,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_15', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 2000, 'r0_': 0}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_15(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 50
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
    tmp0 = tl.load(in_ptr0 + (x0 + 50*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (x0 + 50*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tl.load(in_ptr2 + (x0 + 50*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp5 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp3, 0)
    tmp8 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp9 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp10, tmp11, tmp12 = triton_helpers.welford(tmp7, tmp8, tmp9, 1)
    tmp13 = tmp10[:, None]
    tmp14 = tmp11[:, None]
    tmp15 = tmp12[:, None]
    tl.store(out_ptr0 + (x0), tmp13, xmask)
    tl.store(out_ptr1 + (x0), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/o5/co5pczjb4w5alria3lzz4qis3ebcvfuu6pg4xiiuucxzvdgpvh7k.py
# Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token_1 => view_87
#   flatten_2 => view_88
#   layer_norm_16 => add_57, add_58, mul_56, mul_57, rsqrt_16, sub_16, var_mean_16
#   transpose_11 => permute_52
#   x_100 => permute_54
#   x_101 => cat_2
#   x_97 => slice_4
#   x_98 => view_85
#   x_99 => convolution_2
# Graph fragment:
#   %addmm_33 : Tensor "f32[1, 256][256, 1]cuda:0" = PlaceHolder[target=addmm_33]
#   %buf161 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0" = PlaceHolder[target=buf161]
#   %arg106_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %getitem_89 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=getitem_89]
#   %buf166 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=buf166]
#   %arg109_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg109_1]
#   %arg110_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg110_1]
#   %view_87 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [1, 1, 256]), kwargs = {})
#   %slice_4 : Tensor "f32[1, 196, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_56, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_52 : Tensor "f32[1, 128, 196][25216, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_4, [0, 2, 1]), kwargs = {})
#   %view_85 : Tensor "f32[1, 128, 14, 14][25216, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_52, [1, 128, 14, 14]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_85, %arg105_1, %arg106_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 128), kwargs = {})
#   %view_88 : Tensor "f32[1, 256, 49][12544, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_2, [1, 256, 49]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_88, [0, 2, 1]), kwargs = {})
#   %cat_2 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_87, %permute_54], 1), kwargs = {})
#   %var_mean_16 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_2, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_2, %getitem_89), kwargs = {})
#   %add_57 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_88, 1e-06), kwargs = {})
#   %rsqrt_16 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_57,), kwargs = {})
#   %mul_56 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_16), kwargs = {})
#   %mul_57 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_56, %arg109_1), kwargs = {})
#   %add_58 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_57, %arg110_1), kwargs = {})
#   return %add_58
triton_poi_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_16 = async_compile.triton('triton_poi_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_16', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 16384}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 7, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 106896}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_16(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 12800
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 256
    x0 = (xindex % 256)
    x2 = xindex
    tmp17 = tl.load(in_ptr3 + (x1), xmask, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp26 = tl.load(in_ptr5 + (x0), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 50, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (49*x0 + ((((-1) + x1) % 49))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp7, tmp15)
    tmp18 = tmp16 - tmp17
    tmp20 = tl.full([1], 256.0, tl.float32)
    tmp21 = (tmp19 / tmp20)
    tmp22 = tl.full([1], 1e-06, tl.float32)
    tmp23 = tmp21 + tmp22
    tmp24 = libdevice.rsqrt(tmp23)
    tmp25 = tmp18 * tmp24
    tmp27 = tmp25 * tmp26
    tmp29 = tmp27 + tmp28
    tl.store(out_ptr0 + (x2), tmp29, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mp/cmpy4hvrcj2pn2fau6hl4jlxxy3zmi2ha4pnmfg5t6ynlpfl6ngt.py
# Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, x_104, x_106, layer_norm_17], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.addmm, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_token_1 => view_87
#   flatten_2 => view_88
#   layer_norm_17 => add_60, add_61, mul_58, mul_59, rsqrt_17, sub_17, var_mean_17
#   transpose_11 => permute_52
#   x_100 => permute_54
#   x_101 => cat_2
#   x_104 => add_tensor_11, view_94
#   x_106 => add_59
#   x_97 => slice_4
#   x_98 => view_85
#   x_99 => convolution_2
# Graph fragment:
#   %addmm_33 : Tensor "f32[1, 256][256, 1]cuda:0" = PlaceHolder[target=addmm_33]
#   %buf161 : Tensor "f32[1, 256, 7, 7][12544, 49, 7, 1]cuda:0" = PlaceHolder[target=buf161]
#   %arg106_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg106_1]
#   %arg114_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg114_1]
#   %mm_default_11 : Tensor "f32[50, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_11]
#   %add_59 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0" = PlaceHolder[target=add_59]
#   %getitem_98 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=getitem_98]
#   %buf178 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=buf178]
#   %arg115_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg115_1]
#   %arg116_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg116_1]
#   %view_87 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_33, [1, 1, 256]), kwargs = {})
#   %slice_4 : Tensor "f32[1, 196, 128][25216, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_56, 1, 1, 9223372036854775807), kwargs = {})
#   %permute_52 : Tensor "f32[1, 128, 196][25216, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%slice_4, [0, 2, 1]), kwargs = {})
#   %view_85 : Tensor "f32[1, 128, 14, 14][25216, 1, 1792, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_52, [1, 128, 14, 14]), kwargs = {})
#   %convolution_2 : Tensor "f32[1, 256, 7, 7][12544, 1, 1792, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%view_85, %arg105_1, %arg106_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 128), kwargs = {})
#   %view_88 : Tensor "f32[1, 256, 49][12544, 1, 256]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution_2, [1, 256, 49]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 49, 256][12544, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_88, [0, 2, 1]), kwargs = {})
#   %cat_2 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.cat.default](args = ([%view_87, %permute_54], 1), kwargs = {})
#   %add_tensor_11 : Tensor "f32[50, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg114_1, %mm_default_11), kwargs = {})
#   %view_94 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_11, [1, 50, 256]), kwargs = {})
#   %add_59 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat_2, %view_94), kwargs = {})
#   %var_mean_17 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_59, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_59, %getitem_98), kwargs = {})
#   %add_60 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_97, 1e-06), kwargs = {})
#   %rsqrt_17 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_60,), kwargs = {})
#   %mul_58 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_17), kwargs = {})
#   %mul_59 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_58, %arg115_1), kwargs = {})
#   %add_61 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_59, %arg116_1), kwargs = {})
#   return %add_59,%getitem_98,%buf178,%add_61
triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_17 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_17', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_17', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 261120}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_17(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 50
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
    x0 = xindex
    r0_1 = r0_index
    tmp17 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp18 = tl.load(in_out_ptr0 + (r0_1 + 256*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp43 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp45 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1, 1], 50, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (49*r0_1 + ((((-1) + x0) % 49))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (tl.broadcast_to(r0_1, [XBLOCK, R0_BLOCK])), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp7, tmp15)
    tmp19 = tmp17 + tmp18
    tmp20 = tmp16 + tmp19
    tmp21 = tl.broadcast_to(tmp20, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(xmask, tmp21, 0)
    tmp24 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp26 = tl.where(xmask, tmp24, 0)
    tmp27 = tl.sum(tmp26, 1)[:, None].to(tl.float32)
    tmp28 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp29 = (tmp27 / tmp28)
    tmp30 = tmp21 - tmp29
    tmp31 = tmp30 * tmp30
    tmp32 = tl.broadcast_to(tmp31, [XBLOCK, R0_BLOCK])
    tmp34 = tl.where(xmask, tmp32, 0)
    tmp35 = tl.sum(tmp34, 1)[:, None].to(tl.float32)
    tmp36 = tmp20 - tmp29
    tmp37 = tl.full([1, 1], 256.0, tl.float32)
    tmp38 = (tmp35 / tmp37)
    tmp39 = tl.full([1, 1], 1e-06, tl.float32)
    tmp40 = tmp38 + tmp39
    tmp41 = libdevice.rsqrt(tmp40)
    tmp42 = tmp36 * tmp41
    tmp44 = tmp42 * tmp43
    tmp46 = tmp44 + tmp45
    tl.store(in_out_ptr0 + (r0_1 + 256*x0), tmp20, xmask)
    tl.store(out_ptr2 + (r0_1 + 256*x0), tmp46, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/lb/clbljlgsl3ddpokrxckbiirhzqdbaxrmfy6cvs26dpavadcf72h5.py
# Topologically Sorted Source Nodes: [x_107, x_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_107 => add_tensor_10, view_96
#   x_108 => add_62, erf_8, mul_60, mul_61, mul_62
# Graph fragment:
#   %arg118_1 : Tensor "f32[1024][1]cuda:0" = PlaceHolder[target=arg118_1]
#   %mm_default_10 : Tensor "f32[50, 1024][1024, 1]cuda:0" = PlaceHolder[target=mm_default_10]
#   %add_tensor_10 : Tensor "f32[50, 1024][1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg118_1, %mm_default_10), kwargs = {})
#   %view_96 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_10, [1, 50, 1024]), kwargs = {})
#   %mul_60 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_96, 0.5), kwargs = {})
#   %mul_61 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_96, 0.7071067811865476), kwargs = {})
#   %erf_8 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_61,), kwargs = {})
#   %add_62 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_8, 1), kwargs = {})
#   %mul_62 : Tensor "f32[1, 50, 1024][51200, 1024, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_60, %add_62), kwargs = {})
#   return %mul_62
triton_poi_fused__unsafe_view_addmm_gelu_18 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_18', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_18', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 618496}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_18(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 51200
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 1024)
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


# kernel path: /workspace/work/survey/cache/gh/cghswqvngetfcwxnseppnykybykp62viygdra6y3cvscfbmzhwn6.py
# Topologically Sorted Source Nodes: [x_110, x_112, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_18 => add_64, add_65, mul_63, mul_64, rsqrt_18, sub_18, var_mean_18
#   x_110 => add_tensor_9, view_98
#   x_112 => add_63
# Graph fragment:
#   %add_59 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0" = PlaceHolder[target=add_59]
#   %arg120_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg120_1]
#   %mm_default_9 : Tensor "f32[50, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_9]
#   %getitem_100 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=getitem_100]
#   %buf185 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=buf185]
#   %arg121_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg121_1]
#   %arg122_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg122_1]
#   %add_tensor_9 : Tensor "f32[50, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg120_1, %mm_default_9), kwargs = {})
#   %view_98 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_9, [1, 50, 256]), kwargs = {})
#   %add_63 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_98), kwargs = {})
#   %var_mean_18 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_63, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_18 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_63, %getitem_100), kwargs = {})
#   %add_64 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_99, 1e-06), kwargs = {})
#   %rsqrt_18 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_64,), kwargs = {})
#   %mul_63 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_18, %rsqrt_18), kwargs = {})
#   %mul_64 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_63, %arg121_1), kwargs = {})
#   %add_65 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_64, %arg122_1), kwargs = {})
#   return %getitem_100,%buf185,%add_65
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 207872}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 50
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


# kernel path: /workspace/work/survey/cache/qw/cqwijcxy6bqin4rnscpusy5dlh3bjyodmv6xiacvtmitdxrmlpyq.py
# Topologically Sorted Source Nodes: [x_110, x_112, x_115, x_117, layer_norm_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_19 => add_67, add_68, mul_65, mul_66, rsqrt_19, sub_19, var_mean_19
#   x_110 => add_tensor_9, view_98
#   x_112 => add_63
#   x_115 => add_tensor_8, view_104
#   x_117 => add_66
# Graph fragment:
#   %add_59 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0" = PlaceHolder[target=add_59]
#   %arg120_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg120_1]
#   %mm_default_9 : Tensor "f32[50, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_9]
#   %arg126_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg126_1]
#   %mm_default_8 : Tensor "f32[50, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default_8]
#   %add_66 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0" = PlaceHolder[target=add_66]
#   %getitem_109 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=getitem_109]
#   %buf197 : Tensor "f32[1, 50, 1][50, 1, 50]cuda:0" = PlaceHolder[target=buf197]
#   %arg127_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg127_1]
#   %arg128_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg128_1]
#   %add_tensor_9 : Tensor "f32[50, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg120_1, %mm_default_9), kwargs = {})
#   %view_98 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_9, [1, 50, 256]), kwargs = {})
#   %add_63 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_59, %view_98), kwargs = {})
#   %add_tensor_8 : Tensor "f32[50, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg126_1, %mm_default_8), kwargs = {})
#   %view_104 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [1, 50, 256]), kwargs = {})
#   %add_66 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_63, %view_104), kwargs = {})
#   %var_mean_19 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_66, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_66, %getitem_109), kwargs = {})
#   %add_67 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_108, 1e-06), kwargs = {})
#   %rsqrt_19 : Tensor "f32[1, 50, 1][50, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_67,), kwargs = {})
#   %mul_65 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_19), kwargs = {})
#   %mul_66 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_65, %arg127_1), kwargs = {})
#   %add_68 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_66, %arg128_1), kwargs = {})
#   return %add_66,%getitem_109,%buf197,%add_68
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 362496}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 50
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


# kernel path: /workspace/work/survey/cache/uc/cucwbquqkwdqgpy4rqkgt2labi2muqxcdchbyi2gduy53gxig55a.py
# Topologically Sorted Source Nodes: [x_143, x_145, cls_tokens_3, cls_tokens_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.slice, aten.native_layer_norm]
# Source node to ATen node mapping:
#   cls_tokens_3 => slice_5
#   cls_tokens_4 => add_85, add_86, mul_84, mul_85, rsqrt_24, sub_24, var_mean_24
#   x_143 => add_tensor, view_128
#   x_145 => add_84
# Graph fragment:
#   %add_80 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0" = PlaceHolder[target=add_80]
#   %arg156_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg156_1]
#   %mm_default : Tensor "f32[50, 256][256, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %getitem_133 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=getitem_133]
#   %buf242 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0" = PlaceHolder[target=buf242]
#   %arg157_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %arg158_1 : Tensor "f32[256][1]cuda:0" = PlaceHolder[target=arg158_1]
#   %add_tensor : Tensor "f32[50, 256][256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg156_1, %mm_default), kwargs = {})
#   %view_128 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 50, 256]), kwargs = {})
#   %add_84 : Tensor "f32[1, 50, 256][12800, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_80, %view_128), kwargs = {})
#   %slice_5 : Tensor "f32[1, 1, 256][12800, 256, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_84, 1, 0, 1), kwargs = {})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%slice_5, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%slice_5, %getitem_133), kwargs = {})
#   %add_85 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_132, 1e-06), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_85,), kwargs = {})
#   %mul_84 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %mul_85 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %arg157_1), kwargs = {})
#   %add_86 : Tensor "f32[1, 1, 256][256, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %arg158_1), kwargs = {})
#   return %getitem_133,%buf242,%add_86
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_slice_21 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_slice_21', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'constexpr', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'xnumel': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_slice_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'r0_': 7168}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_slice_21(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1
    r0_numel = 256
    R0_BLOCK: tl.constexpr = 256
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = tl.full([XBLOCK], True, tl.int1)[:, None]
    r0_index = tl.arange(0, R0_BLOCK)[None, :]
    r0_offset = 0
    r0_mask = tl.full([R0_BLOCK], True, tl.int1)[None, :]
    roffset = r0_offset
    rindex = r0_index
    r0_0 = r0_index
    tmp0 = tl.load(in_ptr0 + (r0_0), None, eviction_policy='evict_first')
    tmp1 = tl.load(in_ptr1 + (r0_0), None, eviction_policy='evict_first')
    tmp2 = tl.load(in_ptr2 + (r0_0), None, eviction_policy='evict_first')
    tmp24 = tl.load(in_ptr3 + (r0_0), None, eviction_policy='evict_first')
    tmp26 = tl.load(in_ptr4 + (r0_0), None, eviction_policy='evict_first')
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp9 = tl.sum(tmp7, 1)[:, None].to(tl.float32)
    tmp10 = (tl.full([1, 1], 256, tl.int32)).to(tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tmp5 - tmp11
    tmp13 = tmp12 * tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp17 = tmp4 - tmp11
    tmp18 = tl.full([1, 1], 256.0, tl.float32)
    tmp19 = (tmp16 / tmp18)
    tmp20 = tl.full([1, 1], 1e-06, tl.float32)
    tmp21 = tmp19 + tmp20
    tmp22 = libdevice.rsqrt(tmp21)
    tmp23 = tmp17 * tmp22
    tmp25 = tmp23 * tmp24
    tmp27 = tmp25 + tmp26
    tl.store(out_ptr2 + (tl.broadcast_to(r0_0, [XBLOCK, R0_BLOCK])), tmp27, None)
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
        assert_size_stride(arg2_1, (1, 3, 224, 224), (150528, 50176, 224, 1), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 1, 672, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 50176, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (64, 3, 16, 16), (768, 256, 16, 1), 'input')
            buf1 = empty_strided_cuda((64, 3, 16, 16), (768, 1, 48, 3), torch.float32)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_1.run(arg0_1, buf1, 192, 256, stream=raw_stream0)
            del arg0_1
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf2 = extern_kernels.convolution(buf0, buf1, stride=(8, 8), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf2, (1, 64, 27, 27), (46656, 1, 1728, 64), torch.float32, 'torch.ops.aten.convolution.default')
            del buf0
            del buf1
            assert_size_stride_grouped((arg4_1, arg1_1, arg3_1, arg5_1, arg6_1), ((1, 1, 64), (64, ), (1, 64, 27, 27), (64, ), (64, )), ((64, 64, 1), (1, ), (46656, 729, 27, 1), (1, ), (1, )), 'input')
            buf6 = empty_strided_cuda((1, 730, 64), (46720, 64, 1), torch.float32)
            buf7 = buf6; del buf6  # reuse
            # Topologically Sorted Source Nodes: [cls_tokens, x, add, flatten, x_2, x_3, layer_norm], Original ATen: [aten.expand, aten.convolution, aten.add, aten.view, aten.transpose, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2.run(buf7, arg4_1, buf2, arg1_1, arg3_1, arg5_1, arg6_1, 730, 64, stream=raw_stream0)
            del arg5_1
            del arg6_1
            assert_size_stride_grouped((arg8_1, arg7_1), ((192, ), (192, 64)), ((1, ), (64, 1)), 'input')
            buf8 = empty_strided_cuda((730, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm, linear], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg8_1, reinterpret_tensor(buf7, (730, 64), (64, 1), 0), reinterpret_tensor(arg7_1, (64, 192), (1, 64), 0), alpha=1, beta=1, out=buf8)
            del arg7_1
            del arg8_1
            # Topologically Sorted Source Nodes: [linear, reshape, qkv, unbind, x_4], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf8, (1, 2, 730, 32), (140160, 32, 192, 1), 0), reinterpret_tensor(buf8, (1, 2, 730, 32), (140160, 32, 192, 1), 64), reinterpret_tensor(buf8, (1, 2, 730, 32), (140160, 32, 192, 1), 128), None, False)
            del buf8
            buf10 = buf9[0]
            assert_tensor_metadata(buf10, (1, 2, 730, 32), (46720, 32, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf10, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf9
            assert_size_stride(arg9_1, (64, 64), (64, 1), 'input')
            buf14 = reinterpret_tensor(buf7, (730, 64), (64, 1), 0); del buf7  # reuse
            # Topologically Sorted Source Nodes: [transpose_1, x_5, x_6], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf10, (730, 64), (64, 1), 0), reinterpret_tensor(arg9_1, (64, 64), (1, 64), 0), out=buf14)
            del arg9_1
            assert_size_stride_grouped((arg10_1, arg11_1, arg12_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf15 = reinterpret_tensor(buf14, (1, 730, 64), (46720, 64, 1), 0); del buf14  # reuse
            buf19 = reinterpret_tensor(buf10, (1, 730, 64), (46720, 64, 1), 0); del buf10  # reuse
            # Topologically Sorted Source Nodes: [cls_tokens, x, add, flatten, x_2, x_3, x_6, x_8, layer_norm_1], Original ATen: [aten.expand, aten.convolution, aten.add, aten.view, aten.transpose, aten.cat, aten.addmm, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3.run(buf15, arg4_1, buf2, arg1_1, arg3_1, arg10_1, arg11_1, arg12_1, buf19, 730, 64, stream=raw_stream0)
            del arg10_1
            del arg11_1
            del arg12_1
            del arg1_1
            del arg3_1
            del arg4_1
            del buf2
            assert_size_stride(arg13_1, (256, 64), (64, 1), 'input')
            buf20 = empty_strided_cuda((730, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_1, x_9], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (730, 64), (64, 1), 0), reinterpret_tensor(arg13_1, (64, 256), (1, 64), 0), out=buf20)
            del arg13_1
            del buf19
            assert_size_stride(arg14_1, (256, ), (1, ), 'input')
            buf21 = reinterpret_tensor(buf20, (1, 730, 256), (186880, 256, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [x_9, x_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf21, arg14_1, 186880, stream=raw_stream0)
            del arg14_1
            assert_size_stride(arg15_1, (64, 256), (256, 1), 'input')
            buf22 = empty_strided_cuda((730, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_9, x_10, x_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf21, (730, 256), (256, 1), 0), reinterpret_tensor(arg15_1, (256, 64), (1, 256), 0), out=buf22)
            del arg15_1
            del buf21
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf26 = empty_strided_cuda((1, 730, 64), (46720, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_12, x_14, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf15, arg16_1, buf22, arg17_1, arg18_1, buf26, 730, 64, stream=raw_stream0)
            del arg17_1
            del arg18_1
            assert_size_stride_grouped((arg20_1, arg19_1), ((192, ), (192, 64)), ((1, ), (64, 1)), 'input')
            buf27 = empty_strided_cuda((730, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_12, x_14, layer_norm_2, linear_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg20_1, reinterpret_tensor(buf26, (730, 64), (64, 1), 0), reinterpret_tensor(arg19_1, (64, 192), (1, 64), 0), alpha=1, beta=1, out=buf27)
            del arg19_1
            del arg20_1
            # Topologically Sorted Source Nodes: [linear_4, reshape_2, qkv_1, unbind_1, x_15], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf28 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf27, (1, 2, 730, 32), (140160, 32, 192, 1), 0), reinterpret_tensor(buf27, (1, 2, 730, 32), (140160, 32, 192, 1), 64), reinterpret_tensor(buf27, (1, 2, 730, 32), (140160, 32, 192, 1), 128), None, False)
            del buf27
            buf29 = buf28[0]
            assert_tensor_metadata(buf29, (1, 2, 730, 32), (46720, 32, 64, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf29, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf28
            assert_size_stride(arg21_1, (64, 64), (64, 1), 'input')
            buf33 = reinterpret_tensor(buf26, (730, 64), (64, 1), 0); del buf26  # reuse
            # Topologically Sorted Source Nodes: [transpose_2, x_16, x_17], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf29, (730, 64), (64, 1), 0), reinterpret_tensor(arg21_1, (64, 64), (1, 64), 0), out=buf33)
            del arg21_1
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1), ((64, ), (64, ), (64, )), ((1, ), (1, ), (1, )), 'input')
            buf34 = buf15; del buf15  # reuse
            buf38 = reinterpret_tensor(buf29, (1, 730, 64), (46720, 64, 1), 0); del buf29  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_14, x_17, x_19, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf34, arg16_1, buf22, arg22_1, buf33, arg23_1, arg24_1, buf38, 730, 64, stream=raw_stream0)
            del arg16_1
            del arg22_1
            del arg23_1
            del arg24_1
            del buf22
            del buf33
            assert_size_stride(arg25_1, (256, 64), (64, 1), 'input')
            buf39 = empty_strided_cuda((730, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, x_20], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf38, (730, 64), (64, 1), 0), reinterpret_tensor(arg25_1, (64, 256), (1, 64), 0), out=buf39)
            del arg25_1
            del buf38
            assert_size_stride(arg26_1, (256, ), (1, ), 'input')
            buf40 = reinterpret_tensor(buf39, (1, 730, 256), (186880, 256, 1), 0); del buf39  # reuse
            # Topologically Sorted Source Nodes: [x_20, x_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf40, arg26_1, 186880, stream=raw_stream0)
            del arg26_1
            assert_size_stride(arg27_1, (64, 256), (256, 1), 'input')
            buf41 = empty_strided_cuda((730, 64), (64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_20, x_21, x_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf40, (730, 256), (256, 1), 0), reinterpret_tensor(arg27_1, (256, 64), (1, 256), 0), out=buf41)
            del arg27_1
            del buf40
            assert_size_stride(arg28_1, (64, ), (1, ), 'input')
            buf42 = buf34; del buf34  # reuse
            # Topologically Sorted Source Nodes: [x_23, x_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_7.run(buf42, arg28_1, buf41, 46720, stream=raw_stream0)
            del arg28_1
            del buf41
            assert_size_stride_grouped((arg32_1, arg31_1), ((128, ), (128, 64)), ((1, ), (64, 1)), 'input')
            buf43 = empty_strided_cuda((1, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_23, x_25, cls_tokens_1, cls_token], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.slice, aten.view, aten.t]
            extern_kernels.addmm(arg32_1, reinterpret_tensor(buf42, (1, 64), (0, 1), 0), reinterpret_tensor(arg31_1, (64, 128), (1, 64), 0), alpha=1, beta=1, out=buf43)
            del arg31_1
            del arg32_1
            assert_size_stride(arg29_1, (128, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_26, transpose_3, x_27, x_28], Original ATen: [aten.slice, aten.transpose, aten.view, aten.convolution]
            buf44 = extern_kernels.convolution(reinterpret_tensor(buf42, (1, 64, 27, 27), (64, 1, 1728, 64), 64), arg29_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=64, bias=None)
            assert_tensor_metadata(buf44, (1, 128, 14, 14), (25088, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg29_1
            del buf42
            assert_size_stride_grouped((arg30_1, arg33_1, arg34_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf48 = empty_strided_cuda((1, 197, 128), (25216, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cls_token, x_26, transpose_3, x_27, x_28, flatten_1, x_29, x_30, layer_norm_4], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_8.run(buf43, buf44, arg30_1, arg33_1, arg34_1, buf48, 197, 128, stream=raw_stream0)
            del arg33_1
            del arg34_1
            assert_size_stride_grouped((arg36_1, arg35_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf49 = empty_strided_cuda((197, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_9], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg36_1, reinterpret_tensor(buf48, (197, 128), (128, 1), 0), reinterpret_tensor(arg35_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf49)
            del arg35_1
            del arg36_1
            # Topologically Sorted Source Nodes: [linear_9, reshape_5, qkv_2, unbind_2, x_31], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf50 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf49, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf49, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf49, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            buf51 = buf50[0]
            assert_tensor_metadata(buf51, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf51, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf50
            assert_size_stride(arg37_1, (128, 128), (128, 1), 'input')
            buf55 = reinterpret_tensor(buf48, (197, 128), (128, 1), 0); del buf48  # reuse
            # Topologically Sorted Source Nodes: [transpose_5, x_32, x_33], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf51, (197, 128), (128, 1), 0), reinterpret_tensor(arg37_1, (128, 128), (1, 128), 0), out=buf55)
            del arg37_1
            assert_size_stride_grouped((arg38_1, arg39_1, arg40_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf56 = reinterpret_tensor(buf55, (1, 197, 128), (25216, 128, 1), 0); del buf55  # reuse
            buf60 = reinterpret_tensor(buf51, (1, 197, 128), (25216, 128, 1), 0); del buf51  # reuse
            # Topologically Sorted Source Nodes: [cls_token, x_26, transpose_3, x_27, x_28, flatten_1, x_29, x_30, x_33, x_35, layer_norm_5], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_9.run(buf56, buf43, buf44, arg30_1, arg38_1, arg39_1, arg40_1, buf60, 197, 128, stream=raw_stream0)
            del arg30_1
            del arg38_1
            del arg39_1
            del arg40_1
            del buf43
            del buf44
            assert_size_stride(arg41_1, (512, 128), (128, 1), 'input')
            buf61 = empty_strided_cuda((197, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_5, x_36], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf60, (197, 128), (128, 1), 0), reinterpret_tensor(arg41_1, (128, 512), (1, 128), 0), out=buf61)
            del arg41_1
            assert_size_stride(arg42_1, (512, ), (1, ), 'input')
            buf62 = reinterpret_tensor(buf61, (1, 197, 512), (100864, 512, 1), 0); del buf61  # reuse
            # Topologically Sorted Source Nodes: [x_36, x_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf62, arg42_1, 100864, stream=raw_stream0)
            del arg42_1
            assert_size_stride(arg43_1, (128, 512), (512, 1), 'input')
            buf63 = reinterpret_tensor(buf60, (197, 128), (128, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [x_36, x_37, x_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf62, (197, 512), (512, 1), 0), reinterpret_tensor(arg43_1, (512, 128), (1, 512), 0), out=buf63)
            del arg43_1
            assert_size_stride_grouped((arg44_1, arg45_1, arg46_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf67 = empty_strided_cuda((1, 197, 128), (25216, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_39, x_41, layer_norm_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf56, arg44_1, buf63, arg45_1, arg46_1, buf67, 197, 128, stream=raw_stream0)
            del arg45_1
            del arg46_1
            assert_size_stride_grouped((arg48_1, arg47_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf68 = buf49; del buf49  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_41, layer_norm_6, linear_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg48_1, reinterpret_tensor(buf67, (197, 128), (128, 1), 0), reinterpret_tensor(arg47_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf68)
            del arg47_1
            del arg48_1
            # Topologically Sorted Source Nodes: [linear_13, reshape_7, qkv_3, unbind_3, x_42], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf69 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf68, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf68, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf68, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            buf70 = buf69[0]
            assert_tensor_metadata(buf70, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf70, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf69
            assert_size_stride(arg49_1, (128, 128), (128, 1), 'input')
            buf74 = reinterpret_tensor(buf67, (197, 128), (128, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [transpose_6, x_43, x_44], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf70, (197, 128), (128, 1), 0), reinterpret_tensor(arg49_1, (128, 128), (1, 128), 0), out=buf74)
            del arg49_1
            assert_size_stride_grouped((arg50_1, arg51_1, arg52_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf75 = buf56; del buf56  # reuse
            buf79 = reinterpret_tensor(buf70, (1, 197, 128), (25216, 128, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [x_39, x_41, x_44, x_46, layer_norm_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf75, arg44_1, buf63, arg50_1, buf74, arg51_1, arg52_1, buf79, 197, 128, stream=raw_stream0)
            del arg44_1
            del arg50_1
            del arg51_1
            del arg52_1
            del buf63
            assert_size_stride(arg53_1, (512, 128), (128, 1), 'input')
            buf80 = reinterpret_tensor(buf62, (197, 512), (512, 1), 0); del buf62  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_7, x_47], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf79, (197, 128), (128, 1), 0), reinterpret_tensor(arg53_1, (128, 512), (1, 128), 0), out=buf80)
            del arg53_1
            assert_size_stride(arg54_1, (512, ), (1, ), 'input')
            buf81 = reinterpret_tensor(buf80, (1, 197, 512), (100864, 512, 1), 0); del buf80  # reuse
            # Topologically Sorted Source Nodes: [x_47, x_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf81, arg54_1, 100864, stream=raw_stream0)
            del arg54_1
            assert_size_stride(arg55_1, (128, 512), (512, 1), 'input')
            buf82 = reinterpret_tensor(buf79, (197, 128), (128, 1), 0); del buf79  # reuse
            # Topologically Sorted Source Nodes: [x_47, x_48, x_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf81, (197, 512), (512, 1), 0), reinterpret_tensor(arg55_1, (512, 128), (1, 512), 0), out=buf82)
            del arg55_1
            assert_size_stride_grouped((arg56_1, arg57_1, arg58_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf86 = reinterpret_tensor(buf74, (1, 197, 128), (25216, 128, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [x_50, x_52, layer_norm_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf75, arg56_1, buf82, arg57_1, arg58_1, buf86, 197, 128, stream=raw_stream0)
            del arg57_1
            del arg58_1
            assert_size_stride_grouped((arg60_1, arg59_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf87 = buf68; del buf68  # reuse
            # Topologically Sorted Source Nodes: [x_50, x_52, layer_norm_8, linear_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg60_1, reinterpret_tensor(buf86, (197, 128), (128, 1), 0), reinterpret_tensor(arg59_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf87)
            del arg59_1
            del arg60_1
            # Topologically Sorted Source Nodes: [linear_17, reshape_9, qkv_4, unbind_4, x_53], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf88 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf87, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf87, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf87, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            buf89 = buf88[0]
            assert_tensor_metadata(buf89, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf89, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf88
            assert_size_stride(arg61_1, (128, 128), (128, 1), 'input')
            buf93 = reinterpret_tensor(buf86, (197, 128), (128, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, x_54, x_55], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf89, (197, 128), (128, 1), 0), reinterpret_tensor(arg61_1, (128, 128), (1, 128), 0), out=buf93)
            del arg61_1
            assert_size_stride_grouped((arg62_1, arg63_1, arg64_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf94 = buf75; del buf75  # reuse
            buf98 = reinterpret_tensor(buf89, (1, 197, 128), (25216, 128, 1), 0); del buf89  # reuse
            # Topologically Sorted Source Nodes: [x_50, x_52, x_55, x_57, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf94, arg56_1, buf82, arg62_1, buf93, arg63_1, arg64_1, buf98, 197, 128, stream=raw_stream0)
            del arg56_1
            del arg62_1
            del arg63_1
            del arg64_1
            del buf82
            assert_size_stride(arg65_1, (512, 128), (128, 1), 'input')
            buf99 = reinterpret_tensor(buf81, (197, 512), (512, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_9, x_58], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf98, (197, 128), (128, 1), 0), reinterpret_tensor(arg65_1, (128, 512), (1, 128), 0), out=buf99)
            del arg65_1
            assert_size_stride(arg66_1, (512, ), (1, ), 'input')
            buf100 = reinterpret_tensor(buf99, (1, 197, 512), (100864, 512, 1), 0); del buf99  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf100, arg66_1, 100864, stream=raw_stream0)
            del arg66_1
            assert_size_stride(arg67_1, (128, 512), (512, 1), 'input')
            buf101 = reinterpret_tensor(buf98, (197, 128), (128, 1), 0); del buf98  # reuse
            # Topologically Sorted Source Nodes: [x_58, x_59, x_61], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf100, (197, 512), (512, 1), 0), reinterpret_tensor(arg67_1, (512, 128), (1, 512), 0), out=buf101)
            del arg67_1
            assert_size_stride_grouped((arg68_1, arg69_1, arg70_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf105 = reinterpret_tensor(buf93, (1, 197, 128), (25216, 128, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [x_61, x_63, layer_norm_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf94, arg68_1, buf101, arg69_1, arg70_1, buf105, 197, 128, stream=raw_stream0)
            del arg69_1
            del arg70_1
            assert_size_stride_grouped((arg72_1, arg71_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf106 = buf87; del buf87  # reuse
            # Topologically Sorted Source Nodes: [x_61, x_63, layer_norm_10, linear_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg72_1, reinterpret_tensor(buf105, (197, 128), (128, 1), 0), reinterpret_tensor(arg71_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf106)
            del arg71_1
            del arg72_1
            # Topologically Sorted Source Nodes: [linear_21, reshape_11, qkv_5, unbind_5, x_64], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf107 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf106, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf106, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf106, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            buf108 = buf107[0]
            assert_tensor_metadata(buf108, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf108, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf107
            assert_size_stride(arg73_1, (128, 128), (128, 1), 'input')
            buf112 = reinterpret_tensor(buf105, (197, 128), (128, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [transpose_8, x_65, x_66], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf108, (197, 128), (128, 1), 0), reinterpret_tensor(arg73_1, (128, 128), (1, 128), 0), out=buf112)
            del arg73_1
            assert_size_stride_grouped((arg74_1, arg75_1, arg76_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf113 = buf94; del buf94  # reuse
            buf117 = reinterpret_tensor(buf108, (1, 197, 128), (25216, 128, 1), 0); del buf108  # reuse
            # Topologically Sorted Source Nodes: [x_61, x_63, x_66, x_68, layer_norm_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf113, arg68_1, buf101, arg74_1, buf112, arg75_1, arg76_1, buf117, 197, 128, stream=raw_stream0)
            del arg68_1
            del arg74_1
            del arg75_1
            del arg76_1
            del buf101
            assert_size_stride(arg77_1, (512, 128), (128, 1), 'input')
            buf118 = reinterpret_tensor(buf100, (197, 512), (512, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_11, x_69], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf117, (197, 128), (128, 1), 0), reinterpret_tensor(arg77_1, (128, 512), (1, 128), 0), out=buf118)
            del arg77_1
            assert_size_stride(arg78_1, (512, ), (1, ), 'input')
            buf119 = reinterpret_tensor(buf118, (1, 197, 512), (100864, 512, 1), 0); del buf118  # reuse
            # Topologically Sorted Source Nodes: [x_69, x_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf119, arg78_1, 100864, stream=raw_stream0)
            del arg78_1
            assert_size_stride(arg79_1, (128, 512), (512, 1), 'input')
            buf120 = reinterpret_tensor(buf117, (197, 128), (128, 1), 0); del buf117  # reuse
            # Topologically Sorted Source Nodes: [x_69, x_70, x_72], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf119, (197, 512), (512, 1), 0), reinterpret_tensor(arg79_1, (512, 128), (1, 512), 0), out=buf120)
            del arg79_1
            assert_size_stride_grouped((arg80_1, arg81_1, arg82_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf124 = reinterpret_tensor(buf112, (1, 197, 128), (25216, 128, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [x_72, x_74, layer_norm_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf113, arg80_1, buf120, arg81_1, arg82_1, buf124, 197, 128, stream=raw_stream0)
            del arg81_1
            del arg82_1
            assert_size_stride_grouped((arg84_1, arg83_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf125 = buf106; del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_72, x_74, layer_norm_12, linear_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg84_1, reinterpret_tensor(buf124, (197, 128), (128, 1), 0), reinterpret_tensor(arg83_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf125)
            del arg83_1
            del arg84_1
            # Topologically Sorted Source Nodes: [linear_25, reshape_13, qkv_6, unbind_6, x_75], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf126 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf125, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf125, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf125, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            buf127 = buf126[0]
            assert_tensor_metadata(buf127, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf127, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf126
            assert_size_stride(arg85_1, (128, 128), (128, 1), 'input')
            buf131 = reinterpret_tensor(buf124, (197, 128), (128, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, x_76, x_77], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf127, (197, 128), (128, 1), 0), reinterpret_tensor(arg85_1, (128, 128), (1, 128), 0), out=buf131)
            del arg85_1
            assert_size_stride_grouped((arg86_1, arg87_1, arg88_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf132 = buf113; del buf113  # reuse
            buf136 = reinterpret_tensor(buf127, (1, 197, 128), (25216, 128, 1), 0); del buf127  # reuse
            # Topologically Sorted Source Nodes: [x_72, x_74, x_77, x_79, layer_norm_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf132, arg80_1, buf120, arg86_1, buf131, arg87_1, arg88_1, buf136, 197, 128, stream=raw_stream0)
            del arg80_1
            del arg86_1
            del arg87_1
            del arg88_1
            del buf120
            assert_size_stride(arg89_1, (512, 128), (128, 1), 'input')
            buf137 = reinterpret_tensor(buf119, (197, 512), (512, 1), 0); del buf119  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_13, x_80], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf136, (197, 128), (128, 1), 0), reinterpret_tensor(arg89_1, (128, 512), (1, 128), 0), out=buf137)
            del arg89_1
            assert_size_stride(arg90_1, (512, ), (1, ), 'input')
            buf138 = reinterpret_tensor(buf137, (1, 197, 512), (100864, 512, 1), 0); del buf137  # reuse
            # Topologically Sorted Source Nodes: [x_80, x_81], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf138, arg90_1, 100864, stream=raw_stream0)
            del arg90_1
            assert_size_stride(arg91_1, (128, 512), (512, 1), 'input')
            buf139 = reinterpret_tensor(buf136, (197, 128), (128, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [x_80, x_81, x_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf138, (197, 512), (512, 1), 0), reinterpret_tensor(arg91_1, (512, 128), (1, 512), 0), out=buf139)
            del arg91_1
            assert_size_stride_grouped((arg92_1, arg93_1, arg94_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf143 = reinterpret_tensor(buf131, (1, 197, 128), (25216, 128, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [x_83, x_85, layer_norm_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_11.run(buf132, arg92_1, buf139, arg93_1, arg94_1, buf143, 197, 128, stream=raw_stream0)
            del arg93_1
            del arg94_1
            assert_size_stride_grouped((arg96_1, arg95_1), ((384, ), (384, 128)), ((1, ), (128, 1)), 'input')
            buf144 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [x_83, x_85, layer_norm_14, linear_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg96_1, reinterpret_tensor(buf143, (197, 128), (128, 1), 0), reinterpret_tensor(arg95_1, (128, 384), (1, 128), 0), alpha=1, beta=1, out=buf144)
            del arg95_1
            del arg96_1
            # Topologically Sorted Source Nodes: [linear_29, reshape_15, qkv_7, unbind_7, x_86], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf145 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf144, (1, 4, 197, 32), (75648, 32, 384, 1), 0), reinterpret_tensor(buf144, (1, 4, 197, 32), (75648, 32, 384, 1), 128), reinterpret_tensor(buf144, (1, 4, 197, 32), (75648, 32, 384, 1), 256), None, False)
            del buf144
            buf146 = buf145[0]
            assert_tensor_metadata(buf146, (1, 4, 197, 32), (25216, 32, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf146, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf145
            assert_size_stride(arg97_1, (128, 128), (128, 1), 'input')
            buf150 = reinterpret_tensor(buf143, (197, 128), (128, 1), 0); del buf143  # reuse
            # Topologically Sorted Source Nodes: [transpose_10, x_87, x_88], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf146, (197, 128), (128, 1), 0), reinterpret_tensor(arg97_1, (128, 128), (1, 128), 0), out=buf150)
            del arg97_1
            assert_size_stride_grouped((arg98_1, arg99_1, arg100_1), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf151 = buf132; del buf132  # reuse
            buf155 = reinterpret_tensor(buf146, (1, 197, 128), (25216, 128, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [x_83, x_85, x_88, x_90, layer_norm_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_12.run(buf151, arg92_1, buf139, arg98_1, buf150, arg99_1, arg100_1, buf155, 197, 128, stream=raw_stream0)
            del arg100_1
            del arg92_1
            del arg98_1
            del arg99_1
            del buf139
            del buf150
            assert_size_stride(arg101_1, (512, 128), (128, 1), 'input')
            buf156 = reinterpret_tensor(buf138, (197, 512), (512, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_15, x_91], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf155, (197, 128), (128, 1), 0), reinterpret_tensor(arg101_1, (128, 512), (1, 128), 0), out=buf156)
            del arg101_1
            assert_size_stride(arg102_1, (512, ), (1, ), 'input')
            buf157 = reinterpret_tensor(buf156, (1, 197, 512), (100864, 512, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [x_91, x_92], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_10.run(buf157, arg102_1, 100864, stream=raw_stream0)
            del arg102_1
            assert_size_stride(arg103_1, (128, 512), (512, 1), 'input')
            buf158 = reinterpret_tensor(buf155, (197, 128), (128, 1), 0); del buf155  # reuse
            # Topologically Sorted Source Nodes: [x_91, x_92, x_94], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf157, (197, 512), (512, 1), 0), reinterpret_tensor(arg103_1, (512, 128), (1, 512), 0), out=buf158)
            del arg103_1
            del buf157
            assert_size_stride(arg104_1, (128, ), (1, ), 'input')
            buf159 = buf151; del buf151  # reuse
            # Topologically Sorted Source Nodes: [x_94, x_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_13.run(buf159, arg104_1, buf158, 25216, stream=raw_stream0)
            del arg104_1
            del buf158
            assert_size_stride_grouped((arg108_1, arg107_1), ((256, ), (256, 128)), ((1, ), (128, 1)), 'input')
            buf160 = empty_strided_cuda((1, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_94, x_96, cls_tokens_2, cls_token_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.slice, aten.view, aten.t]
            extern_kernels.addmm(arg108_1, reinterpret_tensor(buf159, (1, 128), (0, 1), 0), reinterpret_tensor(arg107_1, (128, 256), (1, 128), 0), alpha=1, beta=1, out=buf160)
            del arg107_1
            del arg108_1
            assert_size_stride(arg105_1, (256, 1, 3, 3), (9, 9, 3, 1), 'input')
            # Topologically Sorted Source Nodes: [x_97, transpose_11, x_98, x_99], Original ATen: [aten.slice, aten.transpose, aten.view, aten.convolution]
            buf161 = extern_kernels.convolution(reinterpret_tensor(buf159, (1, 128, 14, 14), (128, 1, 1792, 128), 128), arg105_1, stride=(2, 2), padding=(1, 1), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=128, bias=None)
            assert_tensor_metadata(buf161, (1, 256, 7, 7), (12544, 49, 7, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg105_1
            del buf159
            assert_size_stride(arg106_1, (256, ), (1, ), 'input')
            buf162 = empty_strided_cuda((1, 50, 1, 2), (100, 1, 100, 50), torch.float32)
            buf163 = empty_strided_cuda((1, 50, 1, 2), (100, 1, 100, 50), torch.float32)
            buf164 = empty_strided_cuda((1, 50, 1, 2), (100, 1, 100, 50), torch.float32)
            # Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_14.run(buf160, buf161, arg106_1, buf162, buf163, buf164, 100, 128, stream=raw_stream0)
            buf165 = empty_strided_cuda((1, 50, 1), (50, 1, 50), torch.float32)
            buf166 = empty_strided_cuda((1, 50, 1), (50, 1, 50), torch.float32)
            # Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_15.run(buf162, buf163, buf164, buf165, buf166, 50, 2, stream=raw_stream0)
            del buf162
            del buf163
            del buf164
            assert_size_stride_grouped((arg109_1, arg110_1), ((256, ), (256, )), ((1, ), (1, )), 'input')
            buf168 = empty_strided_cuda((1, 50, 256), (12800, 256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, layer_norm_16], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_cat_convolution_native_layer_norm_slice_transpose_view_16.run(buf160, buf161, arg106_1, buf165, buf166, arg109_1, arg110_1, buf168, 12800, stream=raw_stream0)
            del arg109_1
            del arg110_1
            del buf165
            del buf166
            assert_size_stride_grouped((arg112_1, arg111_1), ((768, ), (768, 256)), ((1, ), (256, 1)), 'input')
            buf169 = empty_strided_cuda((50, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_34], Original ATen: [aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg112_1, reinterpret_tensor(buf168, (50, 256), (256, 1), 0), reinterpret_tensor(arg111_1, (256, 768), (1, 256), 0), alpha=1, beta=1, out=buf169)
            del arg111_1
            del arg112_1
            # Topologically Sorted Source Nodes: [linear_34, reshape_18, qkv_8, unbind_8, x_102], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf170 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf169, (1, 8, 50, 32), (38400, 32, 768, 1), 0), reinterpret_tensor(buf169, (1, 8, 50, 32), (38400, 32, 768, 1), 256), reinterpret_tensor(buf169, (1, 8, 50, 32), (38400, 32, 768, 1), 512), None, False)
            buf171 = buf170[0]
            assert_tensor_metadata(buf171, (1, 8, 50, 32), (12800, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf171, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf170
            assert_size_stride(arg113_1, (256, 256), (256, 1), 'input')
            buf175 = reinterpret_tensor(buf168, (50, 256), (256, 1), 0); del buf168  # reuse
            # Topologically Sorted Source Nodes: [transpose_13, x_103, x_104], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf171, (50, 256), (256, 1), 0), reinterpret_tensor(arg113_1, (256, 256), (1, 256), 0), out=buf175)
            del arg113_1
            assert_size_stride_grouped((arg114_1, arg115_1, arg116_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf176 = reinterpret_tensor(buf175, (1, 50, 256), (12800, 256, 1), 0); del buf175  # reuse
            buf180 = reinterpret_tensor(buf171, (1, 50, 256), (12800, 256, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [cls_token_1, x_97, transpose_11, x_98, x_99, flatten_2, x_100, x_101, x_104, x_106, layer_norm_17], Original ATen: [aten._unsafe_view, aten.slice, aten.transpose, aten.view, aten.convolution, aten.cat, aten.addmm, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_convolution_native_layer_norm_slice_transpose_view_17.run(buf176, buf160, buf161, arg106_1, arg114_1, arg115_1, arg116_1, buf180, 50, 256, stream=raw_stream0)
            del arg106_1
            del arg114_1
            del arg115_1
            del arg116_1
            del buf161
            assert_size_stride(arg117_1, (1024, 256), (256, 1), 'input')
            buf181 = empty_strided_cuda((50, 1024), (1024, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_17, x_107], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf180, (50, 256), (256, 1), 0), reinterpret_tensor(arg117_1, (256, 1024), (1, 256), 0), out=buf181)
            del arg117_1
            assert_size_stride(arg118_1, (1024, ), (1, ), 'input')
            buf182 = reinterpret_tensor(buf181, (1, 50, 1024), (51200, 1024, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [x_107, x_108], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf182, arg118_1, 51200, stream=raw_stream0)
            del arg118_1
            assert_size_stride(arg119_1, (256, 1024), (1024, 1), 'input')
            buf183 = reinterpret_tensor(buf180, (50, 256), (256, 1), 0); del buf180  # reuse
            # Topologically Sorted Source Nodes: [x_107, x_108, x_110], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf182, (50, 1024), (1024, 1), 0), reinterpret_tensor(arg119_1, (1024, 256), (1, 1024), 0), out=buf183)
            del arg119_1
            assert_size_stride_grouped((arg120_1, arg121_1, arg122_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf187 = empty_strided_cuda((1, 50, 256), (12800, 256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_110, x_112, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19.run(buf176, arg120_1, buf183, arg121_1, arg122_1, buf187, 50, 256, stream=raw_stream0)
            del arg121_1
            del arg122_1
            assert_size_stride_grouped((arg124_1, arg123_1), ((768, ), (768, 256)), ((1, ), (256, 1)), 'input')
            buf188 = buf169; del buf169  # reuse
            # Topologically Sorted Source Nodes: [x_110, x_112, layer_norm_18, linear_38], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg124_1, reinterpret_tensor(buf187, (50, 256), (256, 1), 0), reinterpret_tensor(arg123_1, (256, 768), (1, 256), 0), alpha=1, beta=1, out=buf188)
            del arg123_1
            del arg124_1
            # Topologically Sorted Source Nodes: [linear_38, reshape_20, qkv_9, unbind_9, x_113], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf189 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf188, (1, 8, 50, 32), (38400, 32, 768, 1), 0), reinterpret_tensor(buf188, (1, 8, 50, 32), (38400, 32, 768, 1), 256), reinterpret_tensor(buf188, (1, 8, 50, 32), (38400, 32, 768, 1), 512), None, False)
            buf190 = buf189[0]
            assert_tensor_metadata(buf190, (1, 8, 50, 32), (12800, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf190, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf189
            assert_size_stride(arg125_1, (256, 256), (256, 1), 'input')
            buf194 = reinterpret_tensor(buf187, (50, 256), (256, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [transpose_14, x_114, x_115], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf190, (50, 256), (256, 1), 0), reinterpret_tensor(arg125_1, (256, 256), (1, 256), 0), out=buf194)
            del arg125_1
            assert_size_stride_grouped((arg126_1, arg127_1, arg128_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf195 = buf176; del buf176  # reuse
            buf199 = reinterpret_tensor(buf190, (1, 50, 256), (12800, 256, 1), 0); del buf190  # reuse
            # Topologically Sorted Source Nodes: [x_110, x_112, x_115, x_117, layer_norm_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20.run(buf195, arg120_1, buf183, arg126_1, buf194, arg127_1, arg128_1, buf199, 50, 256, stream=raw_stream0)
            del arg120_1
            del arg126_1
            del arg127_1
            del arg128_1
            del buf183
            assert_size_stride(arg129_1, (1024, 256), (256, 1), 'input')
            buf200 = reinterpret_tensor(buf182, (50, 1024), (1024, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_19, x_118], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf199, (50, 256), (256, 1), 0), reinterpret_tensor(arg129_1, (256, 1024), (1, 256), 0), out=buf200)
            del arg129_1
            assert_size_stride(arg130_1, (1024, ), (1, ), 'input')
            buf201 = reinterpret_tensor(buf200, (1, 50, 1024), (51200, 1024, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [x_118, x_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf201, arg130_1, 51200, stream=raw_stream0)
            del arg130_1
            assert_size_stride(arg131_1, (256, 1024), (1024, 1), 'input')
            buf202 = reinterpret_tensor(buf199, (50, 256), (256, 1), 0); del buf199  # reuse
            # Topologically Sorted Source Nodes: [x_118, x_119, x_121], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf201, (50, 1024), (1024, 1), 0), reinterpret_tensor(arg131_1, (1024, 256), (1, 1024), 0), out=buf202)
            del arg131_1
            assert_size_stride_grouped((arg132_1, arg133_1, arg134_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf206 = reinterpret_tensor(buf194, (1, 50, 256), (12800, 256, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [x_121, x_123, layer_norm_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19.run(buf195, arg132_1, buf202, arg133_1, arg134_1, buf206, 50, 256, stream=raw_stream0)
            del arg133_1
            del arg134_1
            assert_size_stride_grouped((arg136_1, arg135_1), ((768, ), (768, 256)), ((1, ), (256, 1)), 'input')
            buf207 = buf188; del buf188  # reuse
            # Topologically Sorted Source Nodes: [x_121, x_123, layer_norm_20, linear_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg136_1, reinterpret_tensor(buf206, (50, 256), (256, 1), 0), reinterpret_tensor(arg135_1, (256, 768), (1, 256), 0), alpha=1, beta=1, out=buf207)
            del arg135_1
            del arg136_1
            # Topologically Sorted Source Nodes: [linear_42, reshape_22, qkv_10, unbind_10, x_124], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf208 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf207, (1, 8, 50, 32), (38400, 32, 768, 1), 0), reinterpret_tensor(buf207, (1, 8, 50, 32), (38400, 32, 768, 1), 256), reinterpret_tensor(buf207, (1, 8, 50, 32), (38400, 32, 768, 1), 512), None, False)
            buf209 = buf208[0]
            assert_tensor_metadata(buf209, (1, 8, 50, 32), (12800, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf209, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf208
            assert_size_stride(arg137_1, (256, 256), (256, 1), 'input')
            buf213 = reinterpret_tensor(buf206, (50, 256), (256, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, x_125, x_126], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf209, (50, 256), (256, 1), 0), reinterpret_tensor(arg137_1, (256, 256), (1, 256), 0), out=buf213)
            del arg137_1
            assert_size_stride_grouped((arg138_1, arg139_1, arg140_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf214 = buf195; del buf195  # reuse
            buf218 = reinterpret_tensor(buf209, (1, 50, 256), (12800, 256, 1), 0); del buf209  # reuse
            # Topologically Sorted Source Nodes: [x_121, x_123, x_126, x_128, layer_norm_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20.run(buf214, arg132_1, buf202, arg138_1, buf213, arg139_1, arg140_1, buf218, 50, 256, stream=raw_stream0)
            del arg132_1
            del arg138_1
            del arg139_1
            del arg140_1
            del buf202
            assert_size_stride(arg141_1, (1024, 256), (256, 1), 'input')
            buf219 = reinterpret_tensor(buf201, (50, 1024), (1024, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_21, x_129], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf218, (50, 256), (256, 1), 0), reinterpret_tensor(arg141_1, (256, 1024), (1, 256), 0), out=buf219)
            del arg141_1
            assert_size_stride(arg142_1, (1024, ), (1, ), 'input')
            buf220 = reinterpret_tensor(buf219, (1, 50, 1024), (51200, 1024, 1), 0); del buf219  # reuse
            # Topologically Sorted Source Nodes: [x_129, x_130], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf220, arg142_1, 51200, stream=raw_stream0)
            del arg142_1
            assert_size_stride(arg143_1, (256, 1024), (1024, 1), 'input')
            buf221 = reinterpret_tensor(buf218, (50, 256), (256, 1), 0); del buf218  # reuse
            # Topologically Sorted Source Nodes: [x_129, x_130, x_132], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf220, (50, 1024), (1024, 1), 0), reinterpret_tensor(arg143_1, (1024, 256), (1, 1024), 0), out=buf221)
            del arg143_1
            assert_size_stride_grouped((arg144_1, arg145_1, arg146_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf225 = reinterpret_tensor(buf213, (1, 50, 256), (12800, 256, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [x_132, x_134, layer_norm_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_19.run(buf214, arg144_1, buf221, arg145_1, arg146_1, buf225, 50, 256, stream=raw_stream0)
            del arg145_1
            del arg146_1
            assert_size_stride_grouped((arg148_1, arg147_1), ((768, ), (768, 256)), ((1, ), (256, 1)), 'input')
            buf226 = buf207; del buf207  # reuse
            # Topologically Sorted Source Nodes: [x_132, x_134, layer_norm_22, linear_46], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg148_1, reinterpret_tensor(buf225, (50, 256), (256, 1), 0), reinterpret_tensor(arg147_1, (256, 768), (1, 256), 0), alpha=1, beta=1, out=buf226)
            del arg147_1
            del arg148_1
            # Topologically Sorted Source Nodes: [linear_46, reshape_24, qkv_11, unbind_11, x_135], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf227 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf226, (1, 8, 50, 32), (38400, 32, 768, 1), 0), reinterpret_tensor(buf226, (1, 8, 50, 32), (38400, 32, 768, 1), 256), reinterpret_tensor(buf226, (1, 8, 50, 32), (38400, 32, 768, 1), 512), None, False)
            del buf226
            buf228 = buf227[0]
            assert_tensor_metadata(buf228, (1, 8, 50, 32), (12800, 32, 256, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf228, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf227
            assert_size_stride(arg149_1, (256, 256), (256, 1), 'input')
            buf232 = reinterpret_tensor(buf225, (50, 256), (256, 1), 0); del buf225  # reuse
            # Topologically Sorted Source Nodes: [transpose_16, x_136, x_137], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf228, (50, 256), (256, 1), 0), reinterpret_tensor(arg149_1, (256, 256), (1, 256), 0), out=buf232)
            del arg149_1
            assert_size_stride_grouped((arg150_1, arg151_1, arg152_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf233 = buf214; del buf214  # reuse
            buf237 = reinterpret_tensor(buf228, (1, 50, 256), (12800, 256, 1), 0); del buf228  # reuse
            # Topologically Sorted Source Nodes: [x_132, x_134, x_137, x_139, layer_norm_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_20.run(buf233, arg144_1, buf221, arg150_1, buf232, arg151_1, arg152_1, buf237, 50, 256, stream=raw_stream0)
            del arg144_1
            del arg150_1
            del arg151_1
            del arg152_1
            del buf221
            del buf232
            assert_size_stride(arg153_1, (1024, 256), (256, 1), 'input')
            buf238 = reinterpret_tensor(buf220, (50, 1024), (1024, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_23, x_140], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf237, (50, 256), (256, 1), 0), reinterpret_tensor(arg153_1, (256, 1024), (1, 256), 0), out=buf238)
            del arg153_1
            assert_size_stride(arg154_1, (1024, ), (1, ), 'input')
            buf239 = reinterpret_tensor(buf238, (1, 50, 1024), (51200, 1024, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [x_140, x_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_18.run(buf239, arg154_1, 51200, stream=raw_stream0)
            del arg154_1
            assert_size_stride(arg155_1, (256, 1024), (1024, 1), 'input')
            buf240 = reinterpret_tensor(buf237, (50, 256), (256, 1), 0); del buf237  # reuse
            # Topologically Sorted Source Nodes: [x_140, x_141, x_143], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf239, (50, 1024), (1024, 1), 0), reinterpret_tensor(arg155_1, (1024, 256), (1, 1024), 0), out=buf240)
            del arg155_1
            del buf239
            assert_size_stride_grouped((arg156_1, arg157_1, arg158_1), ((256, ), (256, ), (256, )), ((1, ), (1, ), (1, )), 'input')
            buf244 = reinterpret_tensor(buf160, (1, 1, 256), (256, 256, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [x_143, x_145, cls_tokens_3, cls_tokens_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.slice, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_slice_21.run(buf233, arg156_1, buf240, arg157_1, arg158_1, buf244, 1, 256, stream=raw_stream0)
            del arg156_1
            del arg157_1
            del arg158_1
            del buf233
            del buf240
            assert_size_stride_grouped((arg160_1, arg159_1), ((1000, ), (1000, 256)), ((1, ), (256, 1)), 'input')
            buf245 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_143, x_145, cls_tokens_3, cls_tokens_4, x_148, x_150], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.slice, aten.native_layer_norm, aten.select, aten.t]
            extern_kernels.addmm(arg160_1, reinterpret_tensor(buf244, (1, 256), (0, 1), 0), reinterpret_tensor(arg159_1, (256, 1000), (1, 256), 0), alpha=1, beta=1, out=buf245)
            del arg159_1
            del arg160_1
            del buf244
        return (buf245, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((64, 3, 16, 16), (768, 256, 16, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((1, 64, 27, 27), (46656, 729, 27, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((1, 1, 64), (64, 64, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((192, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((256, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((64, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((192, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((64, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((256, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((64, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((64, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((128, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((128, 64), (64, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((384, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((128, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((128, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((256, 1, 3, 3), (9, 9, 3, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((256, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((768, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((768, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((768, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((768, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((256, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((1024, 256), (256, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((1024, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((256, 1024), (1024, 1), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg158_1 = rand_strided((256, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((1000, 256), (256, 1), device='cuda:0', dtype=torch.float32)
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

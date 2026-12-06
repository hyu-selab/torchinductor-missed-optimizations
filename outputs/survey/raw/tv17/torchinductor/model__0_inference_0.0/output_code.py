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


# kernel path: /workspace/work/survey/cache/yw/cywukcym6e2xydbamcnpow4pgfa7iavlxjbsfopi57b2ytmzxovf.py
# Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
# Source node to ATen node mapping:
#   input_1 => convolution
# Graph fragment:
#   %arg2_1 : Tensor "f32[1, 3, 224, 224][3, 1, 672, 3]cuda:0" = PlaceHolder[target=arg2_1]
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
    size_hints={'y': 4, 'x': 65536}, tile_hint=TileHint.SQUARE,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused_convolution_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 225792, 'x': 1204224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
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
    tmp0 = tl.load(in_ptr0 + (y0 + 3*x1), xmask & ymask)
    tl.store(out_ptr0 + (x1 + 50176*y0), tmp0, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/yv/cyvjlaqnkxlegdszkmf7isgqq6isuioknt7gi4afr3j5ejiyainj.py
# Topologically Sorted Source Nodes: [input_1, input_2, input_3, layer_norm_1, x_1, permute_2, x_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.clone]
# Source node to ATen node mapping:
#   input_1 => convolution
#   input_2 => permute
#   input_3 => add, add_1, clone, mul, mul_1, rsqrt, sub, var_mean
#   layer_norm_1 => add_2, add_3, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   permute_2 => permute_2
#   x_1 => view_1
#   x_2 => clone_2
# Graph fragment:
#   %buf1 : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0" = PlaceHolder[target=buf1]
#   %arg1_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %getitem_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf3]
#   %arg3_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg3_1]
#   %arg4_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0" = PlaceHolder[target=add_1]
#   %getitem_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_3]
#   %buf7 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf7]
#   %arg5_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %arg6_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %convolution : Tensor "f32[1, 96, 56, 56][301056, 3136, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg2_1, %arg0_1, %arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %permute : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%convolution, [0, 2, 3, 1]), kwargs = {})
#   %clone : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.clone.default](args = (%permute,), kwargs = {memory_format: torch.contiguous_format})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%clone, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%clone, %getitem_1), kwargs = {})
#   %add : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg3_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg4_1), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_3), kwargs = {})
#   %add_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_2, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg5_1), kwargs = {})
#   %add_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg6_1), kwargs = {})
#   %view_1 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_3, [1, 8, 7, 8, 7, 96]), kwargs = {})
#   %permute_2 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 672, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_1, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_2 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_2,), kwargs = {memory_format: torch.contiguous_format})
#   return %getitem_1,%buf3,%add_1,%getitem_3,%buf7,%clone_2
triton_red_fused_clone_convolution_native_layer_norm_permute_view_1 = async_compile.triton('triton_red_fused_clone_convolution_native_layer_norm_permute_view_1', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_clone_convolution_native_layer_norm_permute_view_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 9, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 6021120, 'r0_': 2410368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_clone_convolution_native_layer_norm_permute_view_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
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
        tmp0 = tl.load(in_out_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tmp25_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp25_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp25_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tmp10 = tl.load(in_out_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp11 = tl.load(in_ptr0 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp20 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp22 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp12 = tmp10 + tmp11
        tmp13 = tmp12 - tmp4
        tmp14 = tl.full([1, 1], 96.0, tl.float32)
        tmp15 = (tmp8 / tmp14)
        tmp16 = tl.full([1, 1], 1e-05, tl.float32)
        tmp17 = tmp15 + tmp16
        tmp18 = libdevice.rsqrt(tmp17)
        tmp19 = tmp13 * tmp18
        tmp21 = tmp19 * tmp20
        tmp23 = tmp21 + tmp22
        tmp24 = tl.broadcast_to(tmp23, [XBLOCK, R0_BLOCK])
        tmp25_mean_next, tmp25_m2_next, tmp25_weight_next = triton_helpers.welford_reduce(
            tmp24, tmp25_mean, tmp25_m2, tmp25_weight, roffset == 0
        )
        tmp25_mean = tl.where(r0_mask & xmask, tmp25_mean_next, tmp25_mean)
        tmp25_m2 = tl.where(r0_mask & xmask, tmp25_m2_next, tmp25_m2)
        tmp25_weight = tl.where(r0_mask & xmask, tmp25_weight_next, tmp25_weight)
        tl.store(in_out_ptr0 + (x0 + 3136*r0_1), tmp23, r0_mask & xmask)
    tmp26, tmp27, tmp28 = triton_helpers.welford(tmp25_mean, tmp25_m2, tmp25_weight, 1)
    tmp25 = tmp26[:, None]
    tmp29 = tmp27[:, None]
    tmp30 = tmp28[:, None]
    x2 = (xindex % 7)
    x3 = ((xindex // 7) % 8)
    x4 = ((xindex // 56) % 7)
    x5 = xindex // 392
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_1 = r0_index
        tl.debug_barrier()
        tmp31 = tl.load(in_out_ptr0 + (x0 + 3136*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp39 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp41 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp32 = tmp31 - tmp25
        tmp33 = tl.full([1, 1], 96.0, tl.float32)
        tmp34 = (tmp29 / tmp33)
        tmp35 = tl.full([1, 1], 1e-05, tl.float32)
        tmp36 = tmp34 + tmp35
        tmp37 = libdevice.rsqrt(tmp36)
        tmp38 = tmp32 * tmp37
        tmp40 = tmp38 * tmp39
        tmp42 = tmp40 + tmp41
        tl.store(out_ptr4 + (r0_1 + 96*x2 + 672*x4 + 4704*x3 + 37632*x5), tmp42, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/mj/cmj7rr2yabsv75mly5tz2ejacp3j7sxvpseo7r6ihqdgbm63vssu.py
# Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, q, q_1, attn], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
# Source node to ATen node mapping:
#   attn => clone_3
#   q => select
#   q_1 => mul_4
#   qkv => add_tensor_45, view_4
#   qkv_1 => permute_4
#   reshape_1 => view_5
# Graph fragment:
#   %arg11_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm_default_45 : Tensor "f32[3136, 288][288, 1]cuda:0" = PlaceHolder[target=mm_default_45]
#   %add_tensor_45 : Tensor "f32[3136, 288][288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_45), kwargs = {})
#   %view_4 : Tensor "f32[64, 49, 288][14112, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_45, [64, 49, 288]), kwargs = {})
#   %view_5 : Tensor "f32[64, 49, 3, 3, 32][14112, 288, 96, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [64, 49, 3, 3, 32]), kwargs = {})
#   %permute_4 : Tensor "f32[3, 64, 3, 49, 32][96, 14112, 32, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [2, 0, 3, 1, 4]), kwargs = {})
#   %select : Tensor "f32[64, 3, 49, 32][14112, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_4, 0, 0), kwargs = {})
#   %mul_4 : Tensor "f32[64, 3, 49, 32][4704, 32, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select, 0.1767766952966369), kwargs = {})
#   %clone_3 : Tensor "f32[64, 3, 49, 32][4704, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_3
triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3613056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 3)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 4704
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 32*x2 + 288*x1 + 14112*x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.1767766952966369, tl.float32)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x4), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/il/cilfkxlfdx4knt2zs5g6y2gedhiinsozy7bis34b4jcawh7jxkj2.py
# Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, k, transpose, attn], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attn => clone_4
#   k => select_1
#   qkv => add_tensor_45, view_4
#   qkv_1 => permute_4
#   reshape_1 => view_5
#   transpose => permute_5
# Graph fragment:
#   %arg11_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm_default_45 : Tensor "f32[3136, 288][288, 1]cuda:0" = PlaceHolder[target=mm_default_45]
#   %add_tensor_45 : Tensor "f32[3136, 288][288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_45), kwargs = {})
#   %view_4 : Tensor "f32[64, 49, 288][14112, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_45, [64, 49, 288]), kwargs = {})
#   %view_5 : Tensor "f32[64, 49, 3, 3, 32][14112, 288, 96, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [64, 49, 3, 3, 32]), kwargs = {})
#   %permute_4 : Tensor "f32[3, 64, 3, 49, 32][96, 14112, 32, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_1 : Tensor "f32[64, 3, 49, 32][14112, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_4, 0, 1), kwargs = {})
#   %permute_5 : Tensor "f32[64, 3, 32, 49][14112, 32, 1, 288]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%select_1, [0, 1, 3, 2]), kwargs = {})
#   %clone_4 : Tensor "f32[64, 3, 32, 49][4704, 1568, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_1,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_4
triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 8192, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 1204224, 'x': 2408832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 6144
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = (yindex % 96)
    x2 = xindex
    y1 = yindex // 96
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (96 + y0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (96 + y0 + 288*x2 + 14112*y1), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x2 + 49*y3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/y7/cy7t7bzt6pl6oaejv6h2xbb3f52gtnrbjcz6ccty3hksmd7rezvl.py
# Topologically Sorted Source Nodes: [attn, relative_position_bias, relative_position_bias_1, permute_1, contiguous, relative_position_bias_2, attn_1, attn_2], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn => view_8
#   attn_1 => add_4
#   attn_2 => div, exp_default_11, sub_tensor_11
#   contiguous => clone_1
#   permute_1 => permute_1
#   relative_position_bias => index
#   relative_position_bias_1 => view
#   relative_position_bias_2 => unsqueeze
# Graph fragment:
#   %bmm : Tensor "f32[192, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm]
#   %arg8_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg8_1]
#   %arg7_1 : Tensor "f32[169, 3][3, 1]cuda:0" = PlaceHolder[target=arg7_1]
#   %getitem_80 : Tensor "f32[64, 3, 49, 1][147, 49, 1, 9408]cuda:0" = PlaceHolder[target=getitem_80]
#   %getitem_81 : Tensor "f32[64, 3, 49, 1][147, 49, 1, 9408]cuda:0" = PlaceHolder[target=getitem_81]
#   %view_8 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [64, 3, 49, 49]), kwargs = {})
#   %index : Tensor "f32[2401, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg7_1, [%arg8_1]), kwargs = {})
#   %view : Tensor "f32[49, 49, 3][147, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index, [49, 49, -1]), kwargs = {})
#   %permute_1 : Tensor "f32[3, 49, 49][1, 147, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [2, 0, 1]), kwargs = {})
#   %clone_1 : Tensor "f32[3, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_1,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze : Tensor "f32[1, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_1, 0), kwargs = {})
#   %add_4 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_8, %unsqueeze), kwargs = {})
#   %prepare_softmax_online_default_11 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_4, -1), kwargs = {})
#   %sub_tensor_11 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_4, %getitem_80), kwargs = {})
#   %exp_default_11 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_11,), kwargs = {})
#   %div : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_11, %getitem_81), kwargs = {})
#   return %getitem_80,%getitem_81,%expand_2
triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_4 = async_compile.triton('triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16384, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 5551112}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_4(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 9408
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
    r0_3 = r0_index
    x4 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 3)
    x5 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 3*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, float("-inf"))
    tmp14 = triton_helpers.fmax2(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp9 - tmp14
    tmp16 = libdevice.exp(tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp8 - tmp14
    tmp22 = libdevice.exp(tmp21)
    tmp23 = (tmp22 / tmp20)
    tl.store(out_ptr2 + (r0_3 + 49*x0 + 2432*x5), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6y/c6y4peloajskrebff7nxamcwkz3g4axayvz6bbbpgoinoogs4lkl.py
# Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, v, matmul_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
# Source node to ATen node mapping:
#   matmul_1 => clone_5
#   qkv => add_tensor_45, view_4
#   qkv_1 => permute_4
#   reshape_1 => view_5
#   v => select_2
# Graph fragment:
#   %arg11_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %mm_default_45 : Tensor "f32[3136, 288][288, 1]cuda:0" = PlaceHolder[target=mm_default_45]
#   %add_tensor_45 : Tensor "f32[3136, 288][288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg11_1, %mm_default_45), kwargs = {})
#   %view_4 : Tensor "f32[64, 49, 288][14112, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_45, [64, 49, 288]), kwargs = {})
#   %view_5 : Tensor "f32[64, 49, 3, 3, 32][14112, 288, 96, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_4, [64, 49, 3, 3, 32]), kwargs = {})
#   %permute_4 : Tensor "f32[3, 64, 3, 49, 32][96, 14112, 32, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_5, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_2 : Tensor "f32[64, 3, 49, 32][14112, 32, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_4, 0, 2), kwargs = {})
#   %clone_5 : Tensor "f32[64, 3, 49, 32][4704, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_5
triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3613056}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 3)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 4704
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (192 + x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (192 + x0 + 32*x2 + 288*x1 + 14112*x3), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/me/cme2nzr22cv2cbpcpezz2v7gyw7fk2bw4augrjexj5j7fcn63nfn.py
# Topologically Sorted Source Nodes: [matmul_1, transpose_1, x_3], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_1 => view_11
#   transpose_1 => permute_6
#   x_3 => clone_6
# Graph fragment:
#   %bmm_1 : Tensor "f32[192, 49, 32][1568, 32, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_11 : Tensor "f32[64, 3, 49, 32][4704, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [64, 3, 49, 32]), kwargs = {})
#   %permute_6 : Tensor "f32[64, 49, 3, 32][4704, 32, 1568, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_11, [0, 2, 1, 3]), kwargs = {})
#   %clone_6 : Tensor "f32[64, 49, 3, 32][4704, 96, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_6,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_6
triton_poi_fused_clone_transpose_view_6 = async_compile.triton('triton_poi_fused_clone_transpose_view_6', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_6', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3612672}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_6(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 3)
    x2 = ((xindex // 96) % 49)
    x3 = xindex // 4704
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2 + 1568*x1 + 4704*x3), xmask)
    tl.store(out_ptr0 + (x4), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6x/c6xtfixcor2dmfbj52p6gjpnumgdft3mtk2ntxaiecwa7agjsnvd.py
# Topologically Sorted Source Nodes: [x_4, x_6, permute_4, x_7, x_9, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_2 => add_6, add_7, mul_5, mul_6, rsqrt_2, sub_3, var_mean_2
#   permute_4 => permute_8
#   x_4 => add_tensor_44, view_14
#   x_6 => view_15
#   x_7 => clone_7, view_16
#   x_9 => add_5
# Graph fragment:
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0" = PlaceHolder[target=add_1]
#   %arg12_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_default_44 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_44]
#   %getitem_5 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_5]
#   %buf22 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf22]
#   %arg13_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %arg14_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %add_tensor_44 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_44), kwargs = {})
#   %view_14 : Tensor "f32[64, 49, 96][4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_44, [64, 49, 96]), kwargs = {})
#   %view_15 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_14, [1, 8, 8, 7, 7, 96]), kwargs = {})
#   %permute_8 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 672, 4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_8,), kwargs = {memory_format: torch.contiguous_format})
#   %view_16 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_7, [1, 56, 56, 96]), kwargs = {})
#   %add_5 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %view_16), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_5, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_5, %getitem_5), kwargs = {})
#   %add_6 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_4, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_6,), kwargs = {})
#   %mul_5 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_2), kwargs = {})
#   %mul_6 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_5, %arg13_1), kwargs = {})
#   %add_7 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_6, %arg14_1), kwargs = {})
#   return %getitem_5,%buf22,%add_7
triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_7 = async_compile.triton('triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1204224, 'r0_': 3613824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_7(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 96
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x3 = xindex
    x0 = (xindex % 56)
    x1 = xindex // 56
    tmp6_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp6_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x3 + 3136*r0_2), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_2 + 96*((x0 % 7)) + 672*((x1 % 7)) + 4704*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
        tmp6_mean_next, tmp6_m2_next, tmp6_weight_next = triton_helpers.welford_reduce(
            tmp5, tmp6_mean, tmp6_m2, tmp6_weight, roffset == 0
        )
        tmp6_mean = tl.where(r0_mask & xmask, tmp6_mean_next, tmp6_mean)
        tmp6_m2 = tl.where(r0_mask & xmask, tmp6_m2_next, tmp6_m2)
        tmp6_weight = tl.where(r0_mask & xmask, tmp6_weight_next, tmp6_weight)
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
        tmp12 = tl.load(in_ptr0 + (x3 + 3136*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp13 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp14 = tl.load(in_ptr2 + (r0_2 + 96*((x0 % 7)) + 672*((x1 % 7)) + 4704*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp24 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp26 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp15 = tmp13 + tmp14
        tmp16 = tmp12 + tmp15
        tmp17 = tmp16 - tmp6
        tmp18 = tl.full([1, 1], 96.0, tl.float32)
        tmp19 = (tmp10 / tmp18)
        tmp20 = tl.full([1, 1], 1e-05, tl.float32)
        tmp21 = tmp19 + tmp20
        tmp22 = libdevice.rsqrt(tmp21)
        tmp23 = tmp17 * tmp22
        tmp25 = tmp23 * tmp24
        tmp27 = tmp25 + tmp26
        tl.store(out_ptr2 + (r0_2 + 96*x3), tmp27, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3s/c3sv4hqwyx3wglvdfzkf442qizjf2gkz3a55yg6ip233e5gaaodg.py
# Topologically Sorted Source Nodes: [input_4, input_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_4 => add_tensor_43, view_18
#   input_5 => add_8, erf, mul_7, mul_8, mul_9
# Graph fragment:
#   %arg16_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_43 : Tensor "f32[3136, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_43]
#   %add_tensor_43 : Tensor "f32[3136, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_43), kwargs = {})
#   %view_18 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_43, [1, 56, 56, 384]), kwargs = {})
#   %mul_7 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_18, 0.5), kwargs = {})
#   %mul_8 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_18, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_8,), kwargs = {})
#   %add_8 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_9 : Tensor "f32[1, 56, 56, 384][1204224, 21504, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %add_8), kwargs = {})
#   return %mul_9
triton_poi_fused__unsafe_view_addmm_gelu_8 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_8', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_8', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 14452224}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_8(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/f7/cf7sni6lyraswtekw6fffp3nnzxc6yw2jhmlxrfajeu74acnwvgz.py
# Topologically Sorted Source Nodes: [x_4, x_6, permute_4, x_7, x_9, input_7, x_10, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_7 => add_tensor_42, view_20
#   layer_norm_3 => var_mean_3
#   permute_4 => permute_8
#   x_10 => add_9
#   x_4 => add_tensor_44, view_14
#   x_6 => view_15
#   x_7 => clone_7, view_16
#   x_9 => add_5
# Graph fragment:
#   %add_1 : Tensor "f32[1, 56, 56, 96][301056, 56, 1, 3136]cuda:0" = PlaceHolder[target=add_1]
#   %arg12_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %mm_default_44 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_44]
#   %arg18_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %mm_default_42 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_42]
#   %add_9 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_9]
#   %add_tensor_44 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg12_1, %mm_default_44), kwargs = {})
#   %view_14 : Tensor "f32[64, 49, 96][4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_44, [64, 49, 96]), kwargs = {})
#   %view_15 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_14, [1, 8, 8, 7, 7, 96]), kwargs = {})
#   %permute_8 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 672, 4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_15, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_7 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_8,), kwargs = {memory_format: torch.contiguous_format})
#   %view_16 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_7, [1, 56, 56, 96]), kwargs = {})
#   %add_5 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_1, %view_16), kwargs = {})
#   %add_tensor_42 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg18_1, %mm_default_42), kwargs = {})
#   %view_20 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_42, [1, 56, 56, 96]), kwargs = {})
#   %add_9 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_5, %view_20), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_9, [3]), kwargs = {correction: 0, keepdim: True})
#   return %add_9,%getitem_7,%buf30
triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_9 = async_compile.triton('triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_9', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 4096, 'r0_': 128},
    reduction_hint=ReductionHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_9', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 1254400, 'r0_': 4817664}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_9(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 3136
    r0_numel = 96
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x3 = xindex
    x0 = (xindex % 56)
    x1 = xindex // 56
    tmp10_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp10_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = tl.load(in_ptr0 + (x3 + 3136*r0_2), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp2 = tl.load(in_ptr2 + (r0_2 + 96*((x0 % 7)) + 672*((x1 % 7)) + 4704*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp5 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp6 = tl.load(in_out_ptr0 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp3 = tmp1 + tmp2
        tmp4 = tmp0 + tmp3
        tmp7 = tmp5 + tmp6
        tmp8 = tmp4 + tmp7
        tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
        tmp10_mean_next, tmp10_m2_next, tmp10_weight_next = triton_helpers.welford_reduce(
            tmp9, tmp10_mean, tmp10_m2, tmp10_weight, roffset == 0
        )
        tmp10_mean = tl.where(r0_mask & xmask, tmp10_mean_next, tmp10_mean)
        tmp10_m2 = tl.where(r0_mask & xmask, tmp10_m2_next, tmp10_m2)
        tmp10_weight = tl.where(r0_mask & xmask, tmp10_weight_next, tmp10_weight)
        tl.store(in_out_ptr0 + (r0_2 + 96*x3), tmp8, r0_mask & xmask)
    tmp11, tmp12, tmp13 = triton_helpers.welford(tmp10_mean, tmp10_m2, tmp10_weight, 1)
    tmp10 = tmp11[:, None]
    tmp14 = tmp12[:, None]
    tmp15 = tmp13[:, None]
    tl.store(out_ptr0 + (x3), tmp10, xmask)
    tl.store(out_ptr1 + (x3), tmp14, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fx/cfxkgkhhqj3weoop66cspt3jsg3otk2tdgwggdbpyvx2bdhahcxj.py
# Topologically Sorted Source Nodes: [layer_norm_3, x_12, x_13, permute_6, x_14], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   layer_norm_3 => add_10, add_11, mul_10, mul_11, rsqrt_3, sub_4, var_mean_3
#   permute_6 => permute_12
#   x_12 => add_12, add_13, fmod, fmod_1, index_2, index_3, iota, iota_1
#   x_13 => view_22
#   x_14 => clone_9
# Graph fragment:
#   %add_9 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_9]
#   %getitem_7 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf30 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf30]
#   %arg19_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg19_1]
#   %arg20_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg20_1]
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_9, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_9, %getitem_7), kwargs = {})
#   %add_10 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_10,), kwargs = {})
#   %mul_10 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_3), kwargs = {})
#   %mul_11 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_10, %arg19_1), kwargs = {})
#   %add_11 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_11, %arg20_1), kwargs = {})
#   %iota : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_12 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota, 3), kwargs = {})
#   %fmod : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_12, 56), kwargs = {})
#   %index_2 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_11, [None, %fmod]), kwargs = {})
#   %iota_1 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_13 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_1, 3), kwargs = {})
#   %fmod_1 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_13, 56), kwargs = {})
#   %index_3 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_2, [None, None, %fmod_1]), kwargs = {})
#   %view_22 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_3, [1, 8, 7, 8, 7, 96]), kwargs = {})
#   %permute_12 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 672, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_22, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_9 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_12,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_9
triton_poi_fused_clone_native_layer_norm_permute_roll_view_10 = async_compile.triton('triton_poi_fused_clone_native_layer_norm_permute_roll_view_10', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 524288}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_layer_norm_permute_roll_view_10', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3638528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_layer_norm_permute_roll_view_10(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 96)
    x5 = ((xindex // 96) % 56)
    x6 = xindex // 5376
    x2 = ((xindex // 672) % 8)
    x3 = ((xindex // 5376) % 7)
    x4 = xindex // 37632
    x7 = (xindex % 672)
    tmp0 = tl.load(in_ptr0 + (x0 + 96*(((3 + x5) % 56)) + 5376*(((3 + x6) % 56))), xmask)
    tmp1 = tl.load(in_ptr1 + (56*(((3 + x6) % 56)) + (((3 + x5) % 56))), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (56*(((3 + x6) % 56)) + (((3 + x5) % 56))), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 96.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x7 + 672*x3 + 4704*x2 + 37632*x4), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/an/canjsq7cjvbvxttpvf22h3ndzcnp6iv4gqnhsaghmaerq6e3rd7v.py
# Topologically Sorted Source Nodes: [attn_mask, setitem, setitem_1, setitem_2, setitem_3, setitem_4, setitem_5, setitem_6, setitem_7, setitem_8, attn_mask_2], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   attn_mask => full
#   attn_mask_2 => clone_12, permute_17, view_32
#   setitem => full_default
#   setitem_1 => full_default_1
#   setitem_2 => full_default_2
#   setitem_3 => full_default_3
#   setitem_4 => full_default_4
#   setitem_5 => full_default_5
#   setitem_6 => full_default_6
#   setitem_7 => full_default_7
#   setitem_8 => full_default_8
# Graph fragment:
#   %slice_scatter_default_7 : Tensor "f32[56, 56][56, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_7]
#   %slice_scatter_default_9 : Tensor "f32[56, 56][56, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_9]
#   %full : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([56, 56], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default : Tensor "f32[49, 49][49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([49, 49], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full, 0, 0, -7), kwargs = {})
#   %slice_scatter_default : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor, %full_default, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_1 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full, %slice_scatter_default, 0, 0, -7), kwargs = {})
#   %full_default_1 : Tensor "f32[49, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([49, 4], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_1 : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_1, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_2 : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_1, %full_default_1, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_3 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_1, %slice_scatter_default_2, 0, 0, -7), kwargs = {})
#   %full_default_2 : Tensor "f32[49, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([49, 3], 2), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_2 : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_3, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_4 : Tensor "f32[49, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_2, %full_default_2, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_5 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_3, %slice_scatter_default_4, 0, 0, -7), kwargs = {})
#   %full_default_3 : Tensor "f32[4, 49][49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 49], 3), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_3 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_5, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_6 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_3, %full_default_3, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_7 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_5, %slice_scatter_default_6, 0, -7, -3), kwargs = {})
#   %full_default_4 : Tensor "f32[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 4], 4), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_4 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_7, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_8 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_4, %full_default_4, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_9 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_7, %slice_scatter_default_8, 0, -7, -3), kwargs = {})
#   %full_default_5 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_5 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_9, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_10 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_5, %full_default_5, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_11 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_9, %slice_scatter_default_10, 0, -7, -3), kwargs = {})
#   %full_default_6 : Tensor "f32[3, 49][49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 49], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_6 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_11, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_12 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_6, %full_default_6, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_13 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_11, %slice_scatter_default_12, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_7 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_7 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_13, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_14 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_7, %full_default_7, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_15 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_13, %slice_scatter_default_14, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_8 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_8 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_15, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_16 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_8, %full_default_8, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_17 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_15, %slice_scatter_default_16, 0, -3, 9223372036854775807), kwargs = {})
#   %view_32 : Tensor "f32[8, 7, 8, 7][392, 56, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_17, [8, 7, 8, 7]), kwargs = {})
#   %permute_17 : Tensor "f32[8, 8, 7, 7][392, 7, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_32, [0, 2, 1, 3]), kwargs = {})
#   %clone_12 : Tensor "f32[8, 8, 7, 7][392, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_17,), kwargs = {memory_format: torch.contiguous_format})
#   return %slice_scatter_default_7,%slice_scatter_default_9,%clone_12
triton_poi_fused_clone_fill_new_zeros_permute_view_11 = async_compile.triton('triton_poi_fused_clone_fill_new_zeros_permute_view_11', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 4096}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_fill_new_zeros_permute_view_11', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 25088}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_fill_new_zeros_permute_view_11(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 3136
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 56
    x0 = (xindex % 56)
    x2 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 49, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 53, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tmp3 & tmp5
    tmp7 = (x0).to(tl.int64)
    tmp8 = (tmp7).to(tl.int64)
    tmp9 = tl.full([1], 49, tl.int64)
    tmp10 = tmp8 < tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.full([1], 3.0, tl.float32)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = (x1).to(tl.int64)
    tmp16 = (tmp15).to(tl.int64)
    tmp17 = tmp16 < tmp9
    tmp18 = tmp17 & tmp6
    tmp19 = (x0).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 53, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp22 & tmp18
    tmp24 = tl.full([1], 2.0, tl.float32)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp23, tmp24, tmp25)
    tmp27 = (x1).to(tl.int64)
    tmp28 = (tmp27).to(tl.int64)
    tmp29 = tl.full([1], 49, tl.int64)
    tmp30 = tmp28 < tmp29
    tmp31 = tmp30 & tmp18
    tmp32 = (x0).to(tl.int64)
    tmp33 = (tmp32).to(tl.int64)
    tmp34 = tl.full([1], 49, tl.int64)
    tmp35 = tmp33 >= tmp34
    tmp36 = tl.full([1], 53, tl.int64)
    tmp37 = tmp33 < tmp36
    tmp38 = tmp35 & tmp37
    tmp39 = tmp38 & tmp31
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp39, tmp40, tmp41)
    tmp43 = (x1).to(tl.int64)
    tmp44 = (tmp43).to(tl.int64)
    tmp45 = tmp44 < tmp34
    tmp46 = tmp45 & tmp31
    tmp47 = (x0).to(tl.int64)
    tmp48 = (tmp47).to(tl.int64)
    tmp49 = tl.full([1], 49, tl.int64)
    tmp50 = tmp48 < tmp49
    tmp51 = tmp50 & tmp46
    tmp52 = tl.full([1], 0.0, tl.float32)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp51, tmp52, tmp53)
    tmp55 = tl.full([1], 0.0, tl.float32)
    tmp56 = tl.where(tmp50, tmp54, tmp55)
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp46, tmp56, tmp57)
    tmp59 = tl.full([1], 0.0, tl.float32)
    tmp60 = tl.where(tmp45, tmp58, tmp59)
    tmp61 = tl.where(tmp38, tmp42, tmp60)
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp31, tmp61, tmp62)
    tmp64 = tmp33 < tmp34
    tmp65 = tmp64 & tmp31
    tmp66 = tl.full([1], 0.0, tl.float32)
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp65, tmp66, tmp67)
    tmp69 = tl.where(tmp64, tmp68, tmp59)
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp31, tmp69, tmp70)
    tmp72 = tl.full([1], 0.0, tl.float32)
    tmp73 = tl.where(tmp30, tmp71, tmp72)
    tmp74 = tl.where(tmp30, tmp63, tmp73)
    tmp75 = tl.where(tmp22, tmp26, tmp74)
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp18, tmp75, tmp76)
    tmp78 = tmp20 >= tmp29
    tmp79 = tmp20 < tmp21
    tmp80 = tmp78 & tmp79
    tmp81 = tmp80 & tmp18
    tmp82 = tl.full([1], 1.0, tl.float32)
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp81, tmp82, tmp83)
    tmp85 = tl.where(tmp80, tmp84, tmp73)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp18, tmp85, tmp86)
    tmp88 = tmp20 < tmp29
    tmp89 = tmp88 & tmp18
    tmp90 = tl.full([1], 0.0, tl.float32)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp89, tmp90, tmp91)
    tmp93 = tl.where(tmp88, tmp92, tmp72)
    tmp94 = tl.full(tmp93.shape, 0.0, tmp93.dtype)
    tmp95 = tl.where(tmp18, tmp93, tmp94)
    tmp96 = tl.full([1], 0.0, tl.float32)
    tmp97 = tl.where(tmp17, tmp95, tmp96)
    tmp98 = tl.where(tmp17, tmp87, tmp97)
    tmp99 = tl.where(tmp17, tmp77, tmp98)
    tmp100 = tl.where(tmp10, tmp14, tmp99)
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp6, tmp100, tmp101)
    tmp103 = tmp1 < tmp2
    tmp104 = (x0).to(tl.int64)
    tmp105 = (tmp104).to(tl.int64)
    tmp106 = tl.full([1], 53, tl.int64)
    tmp107 = tmp105 >= tmp106
    tmp108 = tmp107 & tmp103
    tmp109 = tl.full([1], 2.0, tl.float32)
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp108, tmp109, tmp110)
    tmp112 = (x1).to(tl.int64)
    tmp113 = (tmp112).to(tl.int64)
    tmp114 = tl.full([1], 49, tl.int64)
    tmp115 = tmp113 < tmp114
    tmp116 = tmp115 & tmp103
    tmp117 = (x0).to(tl.int64)
    tmp118 = (tmp117).to(tl.int64)
    tmp119 = tl.full([1], 49, tl.int64)
    tmp120 = tmp118 >= tmp119
    tmp121 = tl.full([1], 53, tl.int64)
    tmp122 = tmp118 < tmp121
    tmp123 = tmp120 & tmp122
    tmp124 = tmp123 & tmp116
    tmp125 = tl.full([1], 1.0, tl.float32)
    tmp126 = tl.full(tmp125.shape, 0.0, tmp125.dtype)
    tmp127 = tl.where(tmp124, tmp125, tmp126)
    tmp128 = (x1).to(tl.int64)
    tmp129 = (tmp128).to(tl.int64)
    tmp130 = tmp129 < tmp119
    tmp131 = tmp130 & tmp116
    tmp132 = (x0).to(tl.int64)
    tmp133 = (tmp132).to(tl.int64)
    tmp134 = tl.full([1], 49, tl.int64)
    tmp135 = tmp133 < tmp134
    tmp136 = tmp135 & tmp131
    tmp137 = tl.full([1], 0.0, tl.float32)
    tmp138 = tl.full(tmp137.shape, 0.0, tmp137.dtype)
    tmp139 = tl.where(tmp136, tmp137, tmp138)
    tmp140 = tl.full([1], 0.0, tl.float32)
    tmp141 = tl.where(tmp135, tmp139, tmp140)
    tmp142 = tl.full(tmp141.shape, 0.0, tmp141.dtype)
    tmp143 = tl.where(tmp131, tmp141, tmp142)
    tmp144 = tl.full([1], 0.0, tl.float32)
    tmp145 = tl.where(tmp130, tmp143, tmp144)
    tmp146 = tl.where(tmp123, tmp127, tmp145)
    tmp147 = tl.full(tmp146.shape, 0.0, tmp146.dtype)
    tmp148 = tl.where(tmp116, tmp146, tmp147)
    tmp149 = tmp118 < tmp119
    tmp150 = tmp149 & tmp116
    tmp151 = tl.full([1], 0.0, tl.float32)
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp150, tmp151, tmp152)
    tmp154 = tl.where(tmp149, tmp153, tmp144)
    tmp155 = tl.full(tmp154.shape, 0.0, tmp154.dtype)
    tmp156 = tl.where(tmp116, tmp154, tmp155)
    tmp157 = tl.full([1], 0.0, tl.float32)
    tmp158 = tl.where(tmp115, tmp156, tmp157)
    tmp159 = tl.where(tmp115, tmp148, tmp158)
    tmp160 = tl.where(tmp107, tmp111, tmp159)
    tmp161 = tl.full(tmp160.shape, 0.0, tmp160.dtype)
    tmp162 = tl.where(tmp103, tmp160, tmp161)
    tmp163 = tmp105 >= tmp114
    tmp164 = tmp105 < tmp106
    tmp165 = tmp163 & tmp164
    tmp166 = tmp165 & tmp103
    tmp167 = tl.full([1], 1.0, tl.float32)
    tmp168 = tl.full(tmp167.shape, 0.0, tmp167.dtype)
    tmp169 = tl.where(tmp166, tmp167, tmp168)
    tmp170 = tl.where(tmp165, tmp169, tmp158)
    tmp171 = tl.full(tmp170.shape, 0.0, tmp170.dtype)
    tmp172 = tl.where(tmp103, tmp170, tmp171)
    tmp173 = tmp105 < tmp114
    tmp174 = tmp173 & tmp103
    tmp175 = tl.full([1], 0.0, tl.float32)
    tmp176 = tl.full(tmp175.shape, 0.0, tmp175.dtype)
    tmp177 = tl.where(tmp174, tmp175, tmp176)
    tmp178 = tl.where(tmp173, tmp177, tmp157)
    tmp179 = tl.full(tmp178.shape, 0.0, tmp178.dtype)
    tmp180 = tl.where(tmp103, tmp178, tmp179)
    tmp181 = tl.full([1], 0.0, tl.float32)
    tmp182 = tl.where(tmp103, tmp180, tmp181)
    tmp183 = tl.where(tmp103, tmp172, tmp182)
    tmp184 = tl.where(tmp103, tmp162, tmp183)
    tmp185 = tl.where(tmp6, tmp102, tmp184)
    tmp186 = tmp8 >= tmp9
    tmp187 = tl.full([1], 53, tl.int64)
    tmp188 = tmp8 < tmp187
    tmp189 = tmp186 & tmp188
    tmp190 = tmp189 & tmp6
    tmp191 = tl.full([1], 4.0, tl.float32)
    tmp192 = tl.full(tmp191.shape, 0.0, tmp191.dtype)
    tmp193 = tl.where(tmp190, tmp191, tmp192)
    tmp194 = tl.where(tmp189, tmp193, tmp185)
    tmp195 = tl.full(tmp194.shape, 0.0, tmp194.dtype)
    tmp196 = tl.where(tmp6, tmp194, tmp195)
    tmp197 = tl.where(tmp6, tmp196, tmp185)
    tmp198 = tmp1 >= tmp4
    tmp199 = (x0).to(tl.int64)
    tmp200 = (tmp199).to(tl.int64)
    tmp201 = tl.full([1], 53, tl.int64)
    tmp202 = tmp200 >= tmp201
    tmp203 = tmp202 & tmp198
    tmp204 = tl.full([1], 8.0, tl.float32)
    tmp205 = tl.full(tmp204.shape, 0.0, tmp204.dtype)
    tmp206 = tl.where(tmp203, tmp204, tmp205)
    tmp207 = (x1).to(tl.int64)
    tmp208 = (tmp207).to(tl.int64)
    tmp209 = tmp208 >= tmp201
    tmp210 = tmp209 & tmp198
    tmp211 = (x0).to(tl.int64)
    tmp212 = (tmp211).to(tl.int64)
    tmp213 = tl.full([1], 49, tl.int64)
    tmp214 = tmp212 >= tmp213
    tmp215 = tl.full([1], 53, tl.int64)
    tmp216 = tmp212 < tmp215
    tmp217 = tmp214 & tmp216
    tmp218 = tmp217 & tmp210
    tmp219 = tl.full([1], 7.0, tl.float32)
    tmp220 = tl.full(tmp219.shape, 0.0, tmp219.dtype)
    tmp221 = tl.where(tmp218, tmp219, tmp220)
    tmp222 = (x1).to(tl.int64)
    tmp223 = (tmp222).to(tl.int64)
    tmp224 = tmp223 >= tmp215
    tmp225 = tmp224 & tmp210
    tmp226 = (x0).to(tl.int64)
    tmp227 = (tmp226).to(tl.int64)
    tmp228 = tl.full([1], 49, tl.int64)
    tmp229 = tmp227 < tmp228
    tmp230 = tmp229 & tmp225
    tmp231 = tl.full([1], 6.0, tl.float32)
    tmp232 = tl.full(tmp231.shape, 0.0, tmp231.dtype)
    tmp233 = tl.where(tmp230, tmp231, tmp232)
    tmp234 = (x1).to(tl.int64)
    tmp235 = (tmp234).to(tl.int64)
    tmp236 = tmp235 >= tmp228
    tmp237 = tl.full([1], 53, tl.int64)
    tmp238 = tmp235 < tmp237
    tmp239 = tmp236 & tmp238
    tmp240 = tmp239 & tmp225
    tmp241 = (x0).to(tl.int64)
    tmp242 = (tmp241).to(tl.int64)
    tmp243 = tl.full([1], 53, tl.int64)
    tmp244 = tmp242 >= tmp243
    tmp245 = tmp244 & tmp240
    tmp246 = tl.full([1], 5.0, tl.float32)
    tmp247 = tl.full(tmp246.shape, 0.0, tmp246.dtype)
    tmp248 = tl.where(tmp245, tmp246, tmp247)
    tmp249 = tl.where(tmp244, tmp248, tmp197)
    tmp250 = tl.full(tmp249.shape, 0.0, tmp249.dtype)
    tmp251 = tl.where(tmp240, tmp249, tmp250)
    tmp252 = tl.where(tmp239, tmp251, tmp197)
    tmp253 = tl.where(tmp229, tmp233, tmp252)
    tmp254 = tl.full(tmp253.shape, 0.0, tmp253.dtype)
    tmp255 = tl.where(tmp225, tmp253, tmp254)
    tmp256 = tmp223 >= tmp213
    tmp257 = tmp223 < tmp215
    tmp258 = tmp256 & tmp257
    tmp259 = tmp258 & tmp210
    tmp260 = (x0).to(tl.int64)
    tmp261 = (tmp260).to(tl.int64)
    tmp262 = tl.full([1], 53, tl.int64)
    tmp263 = tmp261 >= tmp262
    tmp264 = tmp263 & tmp259
    tmp265 = tl.full([1], 5.0, tl.float32)
    tmp266 = tl.full(tmp265.shape, 0.0, tmp265.dtype)
    tmp267 = tl.where(tmp264, tmp265, tmp266)
    tmp268 = tl.where(tmp263, tmp267, tmp197)
    tmp269 = tl.full(tmp268.shape, 0.0, tmp268.dtype)
    tmp270 = tl.where(tmp259, tmp268, tmp269)
    tmp271 = tl.where(tmp258, tmp270, tmp197)
    tmp272 = tl.where(tmp224, tmp255, tmp271)
    tmp273 = tl.where(tmp217, tmp221, tmp272)
    tmp274 = tl.full(tmp273.shape, 0.0, tmp273.dtype)
    tmp275 = tl.where(tmp210, tmp273, tmp274)
    tmp276 = tmp212 < tmp213
    tmp277 = tmp276 & tmp210
    tmp278 = tl.full([1], 6.0, tl.float32)
    tmp279 = tl.full(tmp278.shape, 0.0, tmp278.dtype)
    tmp280 = tl.where(tmp277, tmp278, tmp279)
    tmp281 = tl.where(tmp276, tmp280, tmp271)
    tmp282 = tl.full(tmp281.shape, 0.0, tmp281.dtype)
    tmp283 = tl.where(tmp210, tmp281, tmp282)
    tmp284 = tl.full([1], 49, tl.int64)
    tmp285 = tmp208 >= tmp284
    tmp286 = tmp208 < tmp201
    tmp287 = tmp285 & tmp286
    tmp288 = tmp287 & tmp198
    tmp289 = (x0).to(tl.int64)
    tmp290 = (tmp289).to(tl.int64)
    tmp291 = tl.full([1], 53, tl.int64)
    tmp292 = tmp290 >= tmp291
    tmp293 = tmp292 & tmp288
    tmp294 = tl.full([1], 5.0, tl.float32)
    tmp295 = tl.full(tmp294.shape, 0.0, tmp294.dtype)
    tmp296 = tl.where(tmp293, tmp294, tmp295)
    tmp297 = tl.where(tmp292, tmp296, tmp197)
    tmp298 = tl.full(tmp297.shape, 0.0, tmp297.dtype)
    tmp299 = tl.where(tmp288, tmp297, tmp298)
    tmp300 = tl.where(tmp287, tmp299, tmp197)
    tmp301 = tl.where(tmp209, tmp283, tmp300)
    tmp302 = tl.where(tmp209, tmp275, tmp301)
    tmp303 = tl.where(tmp202, tmp206, tmp302)
    tmp304 = tl.full(tmp303.shape, 0.0, tmp303.dtype)
    tmp305 = tl.where(tmp198, tmp303, tmp304)
    tmp306 = tmp200 >= tmp284
    tmp307 = tmp200 < tmp201
    tmp308 = tmp306 & tmp307
    tmp309 = tmp308 & tmp198
    tmp310 = tl.full([1], 7.0, tl.float32)
    tmp311 = tl.full(tmp310.shape, 0.0, tmp310.dtype)
    tmp312 = tl.where(tmp309, tmp310, tmp311)
    tmp313 = tl.where(tmp308, tmp312, tmp301)
    tmp314 = tl.full(tmp313.shape, 0.0, tmp313.dtype)
    tmp315 = tl.where(tmp198, tmp313, tmp314)
    tmp316 = tmp200 < tmp284
    tmp317 = tmp316 & tmp198
    tmp318 = tl.full([1], 6.0, tl.float32)
    tmp319 = tl.full(tmp318.shape, 0.0, tmp318.dtype)
    tmp320 = tl.where(tmp317, tmp318, tmp319)
    tmp321 = tl.where(tmp316, tmp320, tmp300)
    tmp322 = tl.full(tmp321.shape, 0.0, tmp321.dtype)
    tmp323 = tl.where(tmp198, tmp321, tmp322)
    tmp324 = tmp8 >= tmp187
    tmp325 = tmp324 & tmp6
    tmp326 = tl.full([1], 5.0, tl.float32)
    tmp327 = tl.full(tmp326.shape, 0.0, tmp326.dtype)
    tmp328 = tl.where(tmp325, tmp326, tmp327)
    tmp329 = tl.where(tmp324, tmp328, tmp197)
    tmp330 = tl.full(tmp329.shape, 0.0, tmp329.dtype)
    tmp331 = tl.where(tmp6, tmp329, tmp330)
    tmp332 = tl.where(tmp6, tmp331, tmp197)
    tmp333 = tl.where(tmp198, tmp323, tmp332)
    tmp334 = tl.where(tmp198, tmp315, tmp333)
    tmp335 = tl.where(tmp198, tmp305, tmp334)
    tl.store(in_out_ptr0 + (x2), tmp335, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7w/c7wuw7bc7xpc2aokqsm5suu25d3h4532n6g3haojddnmeyh2aaqo.py
# Topologically Sorted Source Nodes: [attn_4, relative_position_bias_3, relative_position_bias_4, permute_5, contiguous_2, relative_position_bias_5, attn_5, attn_6, setitem_5, setitem_6, setitem_7, setitem_8, attn_mask_2, unsqueeze_2, unsqueeze_3, attn_mask_3, eq, attn_mask_4, ne, masked_fill, unsqueeze_4, unsqueeze_5, attn_7, attn_8, attn_9], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_4 => view_29
#   attn_5 => add_14
#   attn_6 => view_34
#   attn_7 => add_15
#   attn_8 => view_35
#   attn_9 => div_1, exp_default_10, sub_tensor_10
#   attn_mask_2 => clone_12, permute_17, view_32, view_33
#   attn_mask_3 => sub_5
#   attn_mask_4 => full_default_10, where_1
#   contiguous_2 => clone_8
#   eq => eq
#   masked_fill => full_default_9, where
#   ne => ne
#   permute_5 => permute_11
#   relative_position_bias_3 => index_1
#   relative_position_bias_4 => view_21
#   relative_position_bias_5 => unsqueeze_1
#   setitem_5 => full_default_5
#   setitem_6 => full_default_6
#   setitem_7 => full_default_7
#   setitem_8 => full_default_8
#   unsqueeze_2 => unsqueeze_2
#   unsqueeze_3 => unsqueeze_3
#   unsqueeze_4 => unsqueeze_4
#   unsqueeze_5 => unsqueeze_5
# Graph fragment:
#   %bmm_2 : Tensor "f32[192, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_2]
#   %arg22_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %arg21_1 : Tensor "f32[169, 3][3, 1]cuda:0" = PlaceHolder[target=arg21_1]
#   %clone_12 : Tensor "f32[8, 8, 7, 7][392, 7, 56, 1]cuda:0" = PlaceHolder[target=clone_12]
#   %add_15 : Tensor "f32[1, 64, 3, 49, 49][466944, 7296, 2432, 49, 1]cuda:0" = PlaceHolder[target=add_15]
#   %getitem_78 : Tensor "f32[64, 3, 49, 1][147, 49, 1, 9408]cuda:0" = PlaceHolder[target=getitem_78]
#   %getitem_79 : Tensor "f32[64, 3, 49, 1][147, 49, 1, 9408]cuda:0" = PlaceHolder[target=getitem_79]
#   %view_29 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_2, [64, 3, 49, 49]), kwargs = {})
#   %index_1 : Tensor "f32[2401, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg21_1, [%arg22_1]), kwargs = {})
#   %view_21 : Tensor "f32[49, 49, 3][147, 3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_1, [49, 49, -1]), kwargs = {})
#   %permute_11 : Tensor "f32[3, 49, 49][1, 147, 3]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_21, [2, 0, 1]), kwargs = {})
#   %clone_8 : Tensor "f32[3, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_11,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_1 : Tensor "f32[1, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_8, 0), kwargs = {})
#   %add_14 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_29, %unsqueeze_1), kwargs = {})
#   %view_34 : Tensor "f32[1, 64, 3, 49, 49][460992, 7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_14, [1, 64, 3, 49, 49]), kwargs = {})
#   %full_default_5 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_5 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_9, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_10 : Tensor "f32[4, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_5, %full_default_5, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_11 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_9, %slice_scatter_default_10, 0, -7, -3), kwargs = {})
#   %full_default_6 : Tensor "f32[3, 49][49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 49], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_6 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_11, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_12 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_6, %full_default_6, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_13 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_11, %slice_scatter_default_12, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_7 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_7 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_13, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_14 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_7, %full_default_7, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_15 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_13, %slice_scatter_default_14, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_8 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_8 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_15, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_16 : Tensor "f32[3, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_8, %full_default_8, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_17 : Tensor "f32[56, 56][56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_15, %slice_scatter_default_16, 0, -3, 9223372036854775807), kwargs = {})
#   %view_32 : Tensor "f32[8, 7, 8, 7][392, 56, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_17, [8, 7, 8, 7]), kwargs = {})
#   %permute_17 : Tensor "f32[8, 8, 7, 7][392, 7, 56, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_32, [0, 2, 1, 3]), kwargs = {})
#   %clone_12 : Tensor "f32[8, 8, 7, 7][392, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_17,), kwargs = {memory_format: torch.contiguous_format})
#   %view_33 : Tensor "f32[64, 49][49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_12, [64, 49]), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[64, 1, 49][49, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_33, 1), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[64, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_33, 2), kwargs = {})
#   %sub_5 : Tensor "f32[64, 49, 49][2401, 49, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_2, %unsqueeze_3), kwargs = {})
#   %eq : Tensor "b8[64, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sub_5, 0), kwargs = {})
#   %full_default_10 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %ne : Tensor "b8[64, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_5, 0), kwargs = {})
#   %full_default_9 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -100.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[64, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne, %full_default_9, %sub_5), kwargs = {})
#   %where_1 : Tensor "f32[64, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq, %full_default_10, %where), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[64, 1, 49, 49][2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_1, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 64, 1, 49, 49][153664, 2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 0), kwargs = {})
#   %add_15 : Tensor "f32[1, 64, 3, 49, 49][460992, 7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_34, %unsqueeze_5), kwargs = {})
#   %view_35 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_15, [-1, 3, 49, 49]), kwargs = {})
#   %prepare_softmax_online_default_10 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_35, -1), kwargs = {})
#   %sub_tensor_10 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_35, %getitem_78), kwargs = {})
#   %exp_default_10 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_10,), kwargs = {})
#   %div_1 : Tensor "f32[64, 3, 49, 49][7203, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_10, %getitem_79), kwargs = {})
#   return %add_15,%getitem_78,%getitem_79,%expand_6
triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_12 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 16384, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_12', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 12544, 'r0_': 5563656}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_12(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 9408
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
    r0_3 = r0_index
    x5 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 3)
    x2 = xindex // 147
    x4 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (7*((x2 % 8)) + 56*(r0_3 // 7) + 392*(x2 // 8) + ((r0_3 % 7))), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (7*((x2 % 8)) + 56*(x0 // 7) + 392*(x2 // 8) + ((x0 % 7))), xmask, eviction_policy='evict_last')
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 3*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tl.full([1, 1], 0.0, tl.float32)
    tmp13 = tmp11 == tmp12
    tmp14 = tmp11 != tmp12
    tmp15 = tl.full([1, 1], -100.0, tl.float32)
    tmp16 = tl.where(tmp14, tmp15, tmp11)
    tmp17 = tl.where(tmp13, tmp12, tmp16)
    tmp18 = tmp8 + tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(r0_mask & xmask, tmp21, float("-inf"))
    tmp24 = triton_helpers.fmax2(tmp23, 1)[:, None].to(tl.float32)
    tmp25 = tmp19 - tmp24
    tmp26 = libdevice.exp(tmp25)
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
    tmp29 = tl.where(r0_mask & xmask, tmp27, 0)
    tmp30 = tl.sum(tmp29, 1)[:, None].to(tl.float32)
    tmp31 = tmp18 - tmp24
    tmp32 = libdevice.exp(tmp31)
    tmp33 = (tmp32 / tmp30)
    tl.store(in_out_ptr0 + (r0_3 + 49*x0 + 2432*x4), tmp33, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/k5/ck52rlhyx4v56v462mtyvckjt7dtkvwnvoeuygjpz6cljv5kc2fp.py
# Topologically Sorted Source Nodes: [x_16, x_18, permute_9, x_19, x_20, x_22, layer_norm_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_4 => add_19, add_20, mul_13, mul_14, rsqrt_4, sub_7, var_mean_4
#   permute_9 => permute_20
#   x_16 => add_tensor_40, view_41
#   x_18 => view_42
#   x_19 => clone_15, view_43
#   x_20 => add_16, add_17, fmod_2, fmod_3, index_4, index_5, iota_2, iota_3
#   x_22 => add_18
# Graph fragment:
#   %add_9 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_9]
#   %arg26_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %mm_default_40 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_40]
#   %getitem_9 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf49 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 3136]cuda:0" = PlaceHolder[target=buf49]
#   %arg27_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %arg28_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg28_1]
#   %add_tensor_40 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg26_1, %mm_default_40), kwargs = {})
#   %view_41 : Tensor "f32[64, 49, 96][4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_40, [64, 49, 96]), kwargs = {})
#   %view_42 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_41, [1, 8, 8, 7, 7, 96]), kwargs = {})
#   %permute_20 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 672, 4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_42, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_15 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_20,), kwargs = {memory_format: torch.contiguous_format})
#   %view_43 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_15, [1, 56, 56, 96]), kwargs = {})
#   %iota_2 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_16 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 53), kwargs = {})
#   %fmod_2 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_16, 56), kwargs = {})
#   %index_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_43, [None, %fmod_2]), kwargs = {})
#   %iota_3 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_17 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 53), kwargs = {})
#   %fmod_3 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_17, 56), kwargs = {})
#   %index_5 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_4, [None, None, %fmod_3]), kwargs = {})
#   %add_18 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %index_5), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_18, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_7 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_18, %getitem_9), kwargs = {})
#   %add_19 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[1, 56, 56, 1][3136, 56, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_19,), kwargs = {})
#   %mul_13 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_7, %rsqrt_4), kwargs = {})
#   %mul_14 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %arg27_1), kwargs = {})
#   %add_20 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %arg28_1), kwargs = {})
#   return %getitem_9,%buf49,%add_20
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_13 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_13', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_13', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 4818048}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_13(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 56)
    x1 = xindex // 56
    tmp0 = tl.load(in_ptr0 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 96*(((53 + x0) % 7)) + 672*(((53 + x1) % 7)) + 4704*((((53 + x0) // 7) % 8)) + 37632*((((53 + x1) // 7) % 8))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/we/cwe6llzj2yxgvdmx7mwapk223757d3u6o4mykpbluvwmaqh4oskw.py
# Topologically Sorted Source Nodes: [x_16, x_18, permute_9, x_19, x_20, x_22, input_12, x_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
# Source node to ATen node mapping:
#   input_12 => add_tensor_38, view_47
#   permute_9 => permute_20
#   x_16 => add_tensor_40, view_41
#   x_18 => view_42
#   x_19 => clone_15, view_43
#   x_20 => add_16, add_17, fmod_2, fmod_3, index_4, index_5, iota_2, iota_3
#   x_22 => add_18
#   x_23 => add_22
# Graph fragment:
#   %add_9 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_9]
#   %arg26_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg26_1]
#   %mm_default_40 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_40]
#   %arg32_1 : Tensor "f32[96][1]cuda:0" = PlaceHolder[target=arg32_1]
#   %mm_default_38 : Tensor "f32[3136, 96][96, 1]cuda:0" = PlaceHolder[target=mm_default_38]
#   %add_tensor_40 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg26_1, %mm_default_40), kwargs = {})
#   %view_41 : Tensor "f32[64, 49, 96][4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_40, [64, 49, 96]), kwargs = {})
#   %view_42 : Tensor "f32[1, 8, 8, 7, 7, 96][301056, 37632, 4704, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_41, [1, 8, 8, 7, 7, 96]), kwargs = {})
#   %permute_20 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 672, 4704, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_42, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_15 : Tensor "f32[1, 8, 7, 8, 7, 96][301056, 37632, 5376, 672, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_20,), kwargs = {memory_format: torch.contiguous_format})
#   %view_43 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_15, [1, 56, 56, 96]), kwargs = {})
#   %iota_2 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_16 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_2, 53), kwargs = {})
#   %fmod_2 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_16, 56), kwargs = {})
#   %index_4 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_43, [None, %fmod_2]), kwargs = {})
#   %iota_3 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (56,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_17 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_3, 53), kwargs = {})
#   %fmod_3 : Tensor "i64[56][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_17, 56), kwargs = {})
#   %index_5 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_4, [None, None, %fmod_3]), kwargs = {})
#   %add_18 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_9, %index_5), kwargs = {})
#   %add_tensor_38 : Tensor "f32[3136, 96][96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg32_1, %mm_default_38), kwargs = {})
#   %view_47 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_38, [1, 56, 56, 96]), kwargs = {})
#   %add_22 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_18, %view_47), kwargs = {})
#   return %add_22
triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_14 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_14', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_14', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6021888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_14(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 301056
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 96)
    x1 = ((xindex // 96) % 56)
    x2 = xindex // 5376
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0 + 96*(((53 + x1) % 7)) + 672*(((53 + x2) % 7)) + 4704*((((53 + x1) // 7) % 8)) + 37632*((((53 + x2) // 7) % 8))), xmask)
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x3), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ph/cphuzrt7qluzqnni4h4nmra6yetepvk34ofxnhksbuarp6vf3te6.py
# Topologically Sorted Source Nodes: [x0, x1, x2, x3, x_25, x_26], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x0 => slice_70, slice_71
#   x1 => slice_72, slice_73
#   x2 => slice_74, slice_75
#   x3 => slice_76, slice_77
#   x_25 => cat
#   x_26 => add_23, add_24, mul_18, mul_19, rsqrt_5, sub_8, var_mean_5
# Graph fragment:
#   %add_22 : Tensor "f32[1, 56, 56, 96][301056, 5376, 96, 1]cuda:0" = PlaceHolder[target=add_22]
#   %getitem_11 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_11]
#   %buf57 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf57]
#   %mul_18 : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0" = PlaceHolder[target=mul_18]
#   %arg33_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg33_1]
#   %arg34_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg34_1]
#   %slice_70 : Tensor "f32[1, 28, 56, 96][301056, 10752, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_22, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_71 : Tensor "f32[1, 28, 28, 96][301056, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_70, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_72 : Tensor "f32[1, 28, 56, 96][301056, 10752, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_22, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_73 : Tensor "f32[1, 28, 28, 96][301056, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_72, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_74 : Tensor "f32[1, 28, 56, 96][301056, 10752, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_22, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_75 : Tensor "f32[1, 28, 28, 96][301056, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_74, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_76 : Tensor "f32[1, 28, 56, 96][301056, 10752, 96, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_22, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_77 : Tensor "f32[1, 28, 28, 96][301056, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_76, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %cat : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_71, %slice_73, %slice_75, %slice_77], -1), kwargs = {})
#   %var_mean_5 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_8 : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat, %getitem_11), kwargs = {})
#   %add_23 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_10, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_23,), kwargs = {})
#   %mul_18 : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_8, %rsqrt_5), kwargs = {})
#   %mul_19 : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_18, %arg33_1), kwargs = {})
#   %add_24 : Tensor "f32[1, 28, 28, 384][301056, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_19, %arg34_1), kwargs = {})
#   return %getitem_11,%buf57,%mul_18,%add_24
triton_per_fused_cat_native_layer_norm_slice_15 = async_compile.triton('triton_per_fused_cat_native_layer_norm_slice_15', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 1024, 'r0_': 512},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cat_native_layer_norm_slice_15', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 7228416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cat_native_layer_norm_slice_15(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 784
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
    r0_2 = r0_index
    x0 = (xindex % 28)
    x1 = xindex // 28
    x3 = xindex
    tmp47 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp49 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp0 = (r0_2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (r0_2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 96, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (192*x0 + 10752*x1 + (r0_2)), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1, 1], 192, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (5376 + 192*x0 + 10752*x1 + ((-96) + r0_2)), r0_mask & tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1, 1], 288, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr0 + (96 + 192*x0 + 10752*x1 + ((-192) + r0_2)), r0_mask & tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp0 >= tmp14
    tmp19 = tl.full([1, 1], 384, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (5472 + 192*x0 + 10752*x1 + ((-288) + r0_2)), r0_mask & tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp16, tmp17, tmp21)
    tmp23 = tl.where(tmp11, tmp12, tmp22)
    tmp24 = tl.where(tmp6, tmp7, tmp23)
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(r0_mask & xmask, tmp25, 0)
    tmp28 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp30 = tl.where(r0_mask & xmask, tmp28, 0)
    tmp31 = tl.sum(tmp30, 1)[:, None].to(tl.float32)
    tmp32 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tmp25 - tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK, R0_BLOCK])
    tmp38 = tl.where(r0_mask & xmask, tmp36, 0)
    tmp39 = tl.sum(tmp38, 1)[:, None].to(tl.float32)
    tmp40 = tmp24 - tmp33
    tmp41 = tl.full([1, 1], 384.0, tl.float32)
    tmp42 = (tmp39 / tmp41)
    tmp43 = tl.full([1, 1], 1e-05, tl.float32)
    tmp44 = tmp42 + tmp43
    tmp45 = libdevice.rsqrt(tmp44)
    tmp46 = tmp40 * tmp45
    tmp48 = tmp46 * tmp47
    tmp50 = tmp48 + tmp49
    tl.store(in_out_ptr0 + (r0_2 + 384*x3), tmp50, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/oe/coen4cb2zcihgnfg5c4wl76qstpkm2tcipgffznagfq327pkvr66.py
# Topologically Sorted Source Nodes: [x_27, layer_norm_6, x_29, permute_11, x_30], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   layer_norm_6 => add_25, add_26, mul_20, mul_21, rsqrt_6, sub_9, var_mean_6
#   permute_11 => permute_25
#   x_27 => view_49
#   x_29 => view_51
#   x_30 => clone_17
# Graph fragment:
#   %mm : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm]
#   %getitem_13 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_13]
#   %buf63 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf63]
#   %arg36_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %arg37_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg37_1]
#   %view_49 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 28, 28, 192]), kwargs = {})
#   %var_mean_6 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_49, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_9 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_49, %getitem_13), kwargs = {})
#   %add_25 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_12, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %mul_20 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_9, %rsqrt_6), kwargs = {})
#   %mul_21 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_20, %arg36_1), kwargs = {})
#   %add_26 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_21, %arg37_1), kwargs = {})
#   %view_51 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_26, [1, 4, 7, 4, 7, 192]), kwargs = {})
#   %permute_25 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 1344, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_51, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_17 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_25,), kwargs = {memory_format: torch.contiguous_format})
#   return %getitem_13,%buf63,%clone_17
triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_16 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_16', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_16', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2409984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_16(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    x2 = (xindex % 7)
    x3 = ((xindex // 7) % 4)
    x4 = ((xindex // 28) % 7)
    x5 = xindex // 196
    tmp0 = tl.load(in_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 192.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 192*x2 + 1344*x4 + 9408*x3 + 37632*x5), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nz/cnz227ohvdvujbde5mnlkh2xy5qynpo3ms2bz2uhc6q4be4ewuhx.py
# Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, q_4, q_5, attn_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
# Source node to ATen node mapping:
#   attn_11 => clone_18
#   q_4 => select_6
#   q_5 => mul_22
#   qkv_4 => add_tensor_37, view_54
#   qkv_5 => permute_27
#   reshape_10 => view_55
# Graph fragment:
#   %arg42_1 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %mm_default_37 : Tensor "f32[784, 576][576, 1]cuda:0" = PlaceHolder[target=mm_default_37]
#   %add_tensor_37 : Tensor "f32[784, 576][576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, %mm_default_37), kwargs = {})
#   %view_54 : Tensor "f32[16, 49, 576][28224, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_37, [16, 49, 576]), kwargs = {})
#   %view_55 : Tensor "f32[16, 49, 3, 6, 32][28224, 576, 192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_54, [16, 49, 3, 6, 32]), kwargs = {})
#   %permute_27 : Tensor "f32[3, 16, 6, 49, 32][192, 28224, 32, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_55, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_6 : Tensor "f32[16, 6, 49, 32][28224, 32, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_27, 0, 0), kwargs = {})
#   %mul_22 : Tensor "f32[16, 6, 49, 32][9408, 32, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_6, 0.1767766952966369), kwargs = {})
#   %clone_18 : Tensor "f32[16, 6, 49, 32][9408, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_8,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_18
triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1807104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 6)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 9408
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 32*x2 + 576*x1 + 28224*x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.1767766952966369, tl.float32)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x4), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7u/c7ugxoke7owssp4axfsyrpvp7fneaz7a26fcswoijueggnzgyf53.py
# Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, k_2, transpose_4, attn_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attn_11 => clone_19
#   k_2 => select_7
#   qkv_4 => add_tensor_37, view_54
#   qkv_5 => permute_27
#   reshape_10 => view_55
#   transpose_4 => permute_28
# Graph fragment:
#   %arg42_1 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %mm_default_37 : Tensor "f32[784, 576][576, 1]cuda:0" = PlaceHolder[target=mm_default_37]
#   %add_tensor_37 : Tensor "f32[784, 576][576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, %mm_default_37), kwargs = {})
#   %view_54 : Tensor "f32[16, 49, 576][28224, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_37, [16, 49, 576]), kwargs = {})
#   %view_55 : Tensor "f32[16, 49, 3, 6, 32][28224, 576, 192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_54, [16, 49, 3, 6, 32]), kwargs = {})
#   %permute_27 : Tensor "f32[3, 16, 6, 49, 32][192, 28224, 32, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_55, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_7 : Tensor "f32[16, 6, 49, 32][28224, 32, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_27, 0, 1), kwargs = {})
#   %permute_28 : Tensor "f32[16, 6, 32, 49][28224, 32, 1, 576]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%select_7, [0, 1, 3, 2]), kwargs = {})
#   %clone_19 : Tensor "f32[16, 6, 32, 49][9408, 1568, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_9,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_19
triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 4096, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 602112, 'x': 1204992}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 3072
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = tl.full([YBLOCK], True, tl.int1)[:, None]
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = (yindex % 192)
    x2 = xindex
    y1 = yindex // 192
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (192 + y0), None, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (192 + y0 + 576*x2 + 28224*y1), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x2 + 49*y3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qf/cqfigdpn344chrncb7wykgmmbuwways4ea6y4subptkwe52zy62k.py
# Topologically Sorted Source Nodes: [attn_11, relative_position_bias_6, relative_position_bias_7, permute_10, contiguous_4, relative_position_bias_8, attn_12, attn_13], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_11 => view_58
#   attn_12 => add_27
#   attn_13 => div_2, exp_default_9, sub_tensor_9
#   contiguous_4 => clone_16
#   permute_10 => permute_24
#   relative_position_bias_6 => index_6
#   relative_position_bias_7 => view_50
#   relative_position_bias_8 => unsqueeze_6
# Graph fragment:
#   %bmm_4 : Tensor "f32[96, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_4]
#   %arg39_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg39_1]
#   %arg38_1 : Tensor "f32[169, 6][6, 1]cuda:0" = PlaceHolder[target=arg38_1]
#   %getitem_76 : Tensor "f32[16, 6, 49, 1][294, 49, 1, 4704]cuda:0" = PlaceHolder[target=getitem_76]
#   %getitem_77 : Tensor "f32[16, 6, 49, 1][294, 49, 1, 4704]cuda:0" = PlaceHolder[target=getitem_77]
#   %view_58 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_4, [16, 6, 49, 49]), kwargs = {})
#   %index_6 : Tensor "f32[2401, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg38_1, [%arg39_1]), kwargs = {})
#   %view_50 : Tensor "f32[49, 49, 6][294, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_6, [49, 49, -1]), kwargs = {})
#   %permute_24 : Tensor "f32[6, 49, 49][1, 294, 6]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_50, [2, 0, 1]), kwargs = {})
#   %clone_16 : Tensor "f32[6, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_24,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_6 : Tensor "f32[1, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_16, 0), kwargs = {})
#   %add_27 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_58, %unsqueeze_6), kwargs = {})
#   %prepare_softmax_online_default_9 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_27, -1), kwargs = {})
#   %sub_tensor_9 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_27, %getitem_76), kwargs = {})
#   %exp_default_9 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_9,), kwargs = {})
#   %div_2 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_9, %getitem_77), kwargs = {})
#   return %getitem_76,%getitem_77,%expand_10
triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_19 = async_compile.triton('triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_19', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_19', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2785160}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_19(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4704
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
    r0_3 = r0_index
    x4 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 6)
    x5 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 6*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, float("-inf"))
    tmp14 = triton_helpers.fmax2(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp9 - tmp14
    tmp16 = libdevice.exp(tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp8 - tmp14
    tmp22 = libdevice.exp(tmp21)
    tmp23 = (tmp22 / tmp20)
    tl.store(out_ptr2 + (r0_3 + 49*x0 + 2432*x5), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fm/cfm5zzdkuprbvftsy2blxgvtg6yi3shy244temc3m2veaq2gdwec.py
# Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, v_2, matmul_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
# Source node to ATen node mapping:
#   matmul_5 => clone_20
#   qkv_4 => add_tensor_37, view_54
#   qkv_5 => permute_27
#   reshape_10 => view_55
#   v_2 => select_8
# Graph fragment:
#   %arg42_1 : Tensor "f32[576][1]cuda:0" = PlaceHolder[target=arg42_1]
#   %mm_default_37 : Tensor "f32[784, 576][576, 1]cuda:0" = PlaceHolder[target=mm_default_37]
#   %add_tensor_37 : Tensor "f32[784, 576][576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg42_1, %mm_default_37), kwargs = {})
#   %view_54 : Tensor "f32[16, 49, 576][28224, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_37, [16, 49, 576]), kwargs = {})
#   %view_55 : Tensor "f32[16, 49, 3, 6, 32][28224, 576, 192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_54, [16, 49, 3, 6, 32]), kwargs = {})
#   %permute_27 : Tensor "f32[3, 16, 6, 49, 32][192, 28224, 32, 576, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_55, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_8 : Tensor "f32[16, 6, 49, 32][28224, 32, 576, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_27, 0, 2), kwargs = {})
#   %clone_20 : Tensor "f32[16, 6, 49, 32][9408, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_11,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_20
triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1807104}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 6)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 9408
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (384 + x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (384 + x0 + 32*x2 + 576*x1 + 28224*x3), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gd/cgd4cwwfm2lh6biu2azitmiga63gb6wzppyyvepbmuvjhiiuj7a7.py
# Topologically Sorted Source Nodes: [matmul_5, transpose_5, x_31], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_5 => view_61
#   transpose_5 => permute_29
#   x_31 => clone_21
# Graph fragment:
#   %bmm_5 : Tensor "f32[96, 49, 32][1568, 32, 1]cuda:0" = PlaceHolder[target=bmm_5]
#   %view_61 : Tensor "f32[16, 6, 49, 32][9408, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_5, [16, 6, 49, 32]), kwargs = {})
#   %permute_29 : Tensor "f32[16, 49, 6, 32][9408, 32, 1568, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_61, [0, 2, 1, 3]), kwargs = {})
#   %clone_21 : Tensor "f32[16, 49, 6, 32][9408, 192, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_29,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_21
triton_poi_fused_clone_transpose_view_21 = async_compile.triton('triton_poi_fused_clone_transpose_view_21', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_21', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1806336}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_21(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 6)
    x2 = ((xindex // 192) % 49)
    x3 = xindex // 9408
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2 + 1568*x1 + 9408*x3), xmask)
    tl.store(out_ptr0 + (x4), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i6/ci6katj5pcfiv3qwohg2b66bbmqktwqkivzienqlgkh5h6p7u6c2.py
# Topologically Sorted Source Nodes: [x_27, x_32, x_34, permute_13, x_35, x_37, layer_norm_7], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_7 => add_29, add_30, mul_23, mul_24, rsqrt_7, sub_11, var_mean_7
#   permute_13 => permute_31
#   x_27 => view_49
#   x_32 => add_tensor_36, view_64
#   x_34 => view_65
#   x_35 => clone_22, view_66
#   x_37 => add_28
# Graph fragment:
#   %mm : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg43_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %mm_default_36 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_36]
#   %getitem_15 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_15]
#   %buf78 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf78]
#   %arg44_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg44_1]
#   %arg45_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg45_1]
#   %view_49 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 28, 28, 192]), kwargs = {})
#   %add_tensor_36 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, %mm_default_36), kwargs = {})
#   %view_64 : Tensor "f32[16, 49, 192][9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_36, [16, 49, 192]), kwargs = {})
#   %view_65 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_64, [1, 4, 4, 7, 7, 192]), kwargs = {})
#   %permute_31 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 1344, 9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_65, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_22 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_31,), kwargs = {memory_format: torch.contiguous_format})
#   %view_66 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_22, [1, 28, 28, 192]), kwargs = {})
#   %add_28 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_49, %view_66), kwargs = {})
#   %var_mean_7 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_28, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_11 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_28, %getitem_15), kwargs = {})
#   %add_29 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_14, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_29,), kwargs = {})
#   %mul_23 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_11, %rsqrt_7), kwargs = {})
#   %mul_24 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_23, %arg44_1), kwargs = {})
#   %add_30 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_24, %arg45_1), kwargs = {})
#   return %getitem_15,%buf78,%add_30
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_22 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_22', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_22', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2410752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_22(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 28)
    x1 = xindex // 28
    tmp0 = tl.load(in_ptr0 + (r0_2 + 192*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 192*((x0 % 7)) + 1344*((x1 % 7)) + 9408*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 192.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 192*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/n2/cn23n73djvnhwbxw7cezfb7vbeqffyn233lezzon6g4hoyviwmhz.py
# Topologically Sorted Source Nodes: [input_14, input_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_14 => add_tensor_35, view_68
#   input_15 => add_31, erf_2, mul_25, mul_26, mul_27
# Graph fragment:
#   %arg47_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg47_1]
#   %mm_default_35 : Tensor "f32[784, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %add_tensor_35 : Tensor "f32[784, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg47_1, %mm_default_35), kwargs = {})
#   %view_68 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [1, 28, 28, 768]), kwargs = {})
#   %mul_25 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_68, 0.5), kwargs = {})
#   %mul_26 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_68, 0.7071067811865476), kwargs = {})
#   %erf_2 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_26,), kwargs = {})
#   %add_31 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_2, 1), kwargs = {})
#   %mul_27 : Tensor "f32[1, 28, 28, 768][602112, 21504, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_25, %add_31), kwargs = {})
#   return %mul_27
triton_poi_fused__unsafe_view_addmm_gelu_23 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_23', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_23', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 7228416}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_23(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/53/c53rul6fybbhbirhtjftskvulkkhdsjicsco5yijqkqvtfbf4r4b.py
# Topologically Sorted Source Nodes: [x_27, x_32, x_34, permute_13, x_35, x_37, input_17, x_38, layer_norm_8], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_17 => add_tensor_34, view_70
#   layer_norm_8 => var_mean_8
#   permute_13 => permute_31
#   x_27 => view_49
#   x_32 => add_tensor_36, view_64
#   x_34 => view_65
#   x_35 => clone_22, view_66
#   x_37 => add_28
#   x_38 => add_32
# Graph fragment:
#   %mm : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg43_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg43_1]
#   %mm_default_36 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_36]
#   %arg49_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg49_1]
#   %mm_default_34 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0" = PlaceHolder[target=add_32]
#   %view_49 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [1, 28, 28, 192]), kwargs = {})
#   %add_tensor_36 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg43_1, %mm_default_36), kwargs = {})
#   %view_64 : Tensor "f32[16, 49, 192][9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_36, [16, 49, 192]), kwargs = {})
#   %view_65 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_64, [1, 4, 4, 7, 7, 192]), kwargs = {})
#   %permute_31 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 1344, 9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_65, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_22 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_31,), kwargs = {memory_format: torch.contiguous_format})
#   %view_66 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_22, [1, 28, 28, 192]), kwargs = {})
#   %add_28 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_49, %view_66), kwargs = {})
#   %add_tensor_34 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg49_1, %mm_default_34), kwargs = {})
#   %view_70 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [1, 28, 28, 192]), kwargs = {})
#   %add_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_28, %view_70), kwargs = {})
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_32, [3]), kwargs = {correction: 0, keepdim: True})
#   return %add_32,%getitem_17,%buf86
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 12544, 'r0_': 3012096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 28)
    x1 = xindex // 28
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 192*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_2 + 192*((x0 % 7)) + 1344*((x1 % 7)) + 9408*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_2 + 192*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_2 + 192*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr0 + (x3), tmp17, xmask)
    tl.store(out_ptr1 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ws/cwswy6dzacmagvvp23wxbik65dizwrhdzd6p2khwnlvieg4skers.py
# Topologically Sorted Source Nodes: [layer_norm_8, x_40, x_41, permute_15, x_42], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   layer_norm_8 => add_33, add_34, mul_28, mul_29, rsqrt_8, sub_12, var_mean_8
#   permute_15 => permute_35
#   x_40 => add_35, add_36, fmod_4, fmod_5, index_8, index_9, iota_4, iota_5
#   x_41 => view_72
#   x_42 => clone_24
# Graph fragment:
#   %add_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0" = PlaceHolder[target=add_32]
#   %getitem_17 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_17]
#   %buf86 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf86]
#   %arg50_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg50_1]
#   %arg51_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg51_1]
#   %var_mean_8 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_32, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_12 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_32, %getitem_17), kwargs = {})
#   %add_33 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-05), kwargs = {})
#   %rsqrt_8 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_33,), kwargs = {})
#   %mul_28 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_12, %rsqrt_8), kwargs = {})
#   %mul_29 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_28, %arg50_1), kwargs = {})
#   %add_34 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_29, %arg51_1), kwargs = {})
#   %iota_4 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_35 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_4, 3), kwargs = {})
#   %fmod_4 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_35, 28), kwargs = {})
#   %index_8 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_34, [None, %fmod_4]), kwargs = {})
#   %iota_5 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_36 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_5, 3), kwargs = {})
#   %fmod_5 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_36, 28), kwargs = {})
#   %index_9 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_8, [None, None, %fmod_5]), kwargs = {})
#   %view_72 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_9, [1, 4, 7, 4, 7, 192]), kwargs = {})
#   %permute_35 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 1344, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_72, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_24 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_35,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_24
triton_poi_fused_clone_native_layer_norm_permute_roll_view_25 = async_compile.triton('triton_poi_fused_clone_native_layer_norm_permute_roll_view_25', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 262144}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_layer_norm_permute_roll_view_25', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1814144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_layer_norm_permute_roll_view_25(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 192)
    x5 = ((xindex // 192) % 28)
    x6 = xindex // 5376
    x2 = ((xindex // 1344) % 4)
    x3 = ((xindex // 5376) % 7)
    x4 = xindex // 37632
    x7 = (xindex % 1344)
    tmp0 = tl.load(in_ptr0 + (x0 + 192*(((3 + x5) % 28)) + 5376*(((3 + x6) % 28))), xmask)
    tmp1 = tl.load(in_ptr1 + (28*(((3 + x6) % 28)) + (((3 + x5) % 28))), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (28*(((3 + x6) % 28)) + (((3 + x5) % 28))), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 192.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x7 + 1344*x3 + 9408*x2 + 37632*x4), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dy/cdyrjiyr3y2fdqdqbbgfgklndrhymeorqk6ed3yqbb6wigkrlptg.py
# Topologically Sorted Source Nodes: [attn_mask_5, setitem_9, setitem_10, setitem_11, setitem_12, setitem_13, setitem_14, setitem_15, setitem_16, setitem_17, attn_mask_7], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   attn_mask_5 => full_10
#   attn_mask_7 => clone_27, permute_40, view_82
#   setitem_10 => full_default_12
#   setitem_11 => full_default_13
#   setitem_12 => full_default_14
#   setitem_13 => full_default_15
#   setitem_14 => full_default_16
#   setitem_15 => full_default_17
#   setitem_16 => full_default_18
#   setitem_17 => full_default_19
#   setitem_9 => full_default_11
# Graph fragment:
#   %slice_scatter_default_25 : Tensor "f32[28, 28][28, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_25]
#   %slice_scatter_default_27 : Tensor "f32[28, 28][28, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_27]
#   %full_10 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([28, 28], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_11 : Tensor "f32[21, 21][21, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([21, 21], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_9 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full_10, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_18 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_9, %full_default_11, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_19 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_10, %slice_scatter_default_18, 0, 0, -7), kwargs = {})
#   %full_default_12 : Tensor "f32[21, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([21, 4], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_10 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_19, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_20 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_10, %full_default_12, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_21 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_19, %slice_scatter_default_20, 0, 0, -7), kwargs = {})
#   %full_default_13 : Tensor "f32[21, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([21, 3], 2), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_11 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_21, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_22 : Tensor "f32[21, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_11, %full_default_13, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_23 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_21, %slice_scatter_default_22, 0, 0, -7), kwargs = {})
#   %full_default_14 : Tensor "f32[4, 21][21, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 21], 3), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_12 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_23, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_24 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_12, %full_default_14, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_25 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_23, %slice_scatter_default_24, 0, -7, -3), kwargs = {})
#   %full_default_15 : Tensor "f32[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 4], 4), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_13 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_25, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_26 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_13, %full_default_15, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_27 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_25, %slice_scatter_default_26, 0, -7, -3), kwargs = {})
#   %full_default_16 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_14 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_27, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_28 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_14, %full_default_16, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_29 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_27, %slice_scatter_default_28, 0, -7, -3), kwargs = {})
#   %full_default_17 : Tensor "f32[3, 21][21, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 21], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_15 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_29, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_30 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_15, %full_default_17, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_31 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_29, %slice_scatter_default_30, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_18 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_16 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_31, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_32 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_16, %full_default_18, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_33 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_31, %slice_scatter_default_32, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_19 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_17 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_33, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_34 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_17, %full_default_19, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_35 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_33, %slice_scatter_default_34, 0, -3, 9223372036854775807), kwargs = {})
#   %view_82 : Tensor "f32[4, 7, 4, 7][196, 28, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_35, [4, 7, 4, 7]), kwargs = {})
#   %permute_40 : Tensor "f32[4, 4, 7, 7][196, 7, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_82, [0, 2, 1, 3]), kwargs = {})
#   %clone_27 : Tensor "f32[4, 4, 7, 7][196, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_40,), kwargs = {memory_format: torch.contiguous_format})
#   return %slice_scatter_default_25,%slice_scatter_default_27,%clone_27
triton_poi_fused_clone_fill_new_zeros_permute_view_26 = async_compile.triton('triton_poi_fused_clone_fill_new_zeros_permute_view_26', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_fill_new_zeros_permute_view_26', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 6272}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_fill_new_zeros_permute_view_26(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 784
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 28
    x0 = (xindex % 28)
    x2 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 21, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 25, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tmp3 & tmp5
    tmp7 = (x0).to(tl.int64)
    tmp8 = (tmp7).to(tl.int64)
    tmp9 = tl.full([1], 21, tl.int64)
    tmp10 = tmp8 < tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.full([1], 3.0, tl.float32)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = (x1).to(tl.int64)
    tmp16 = (tmp15).to(tl.int64)
    tmp17 = tmp16 < tmp9
    tmp18 = tmp17 & tmp6
    tmp19 = (x0).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 25, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp22 & tmp18
    tmp24 = tl.full([1], 2.0, tl.float32)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp23, tmp24, tmp25)
    tmp27 = (x1).to(tl.int64)
    tmp28 = (tmp27).to(tl.int64)
    tmp29 = tl.full([1], 21, tl.int64)
    tmp30 = tmp28 < tmp29
    tmp31 = tmp30 & tmp18
    tmp32 = (x0).to(tl.int64)
    tmp33 = (tmp32).to(tl.int64)
    tmp34 = tl.full([1], 21, tl.int64)
    tmp35 = tmp33 >= tmp34
    tmp36 = tl.full([1], 25, tl.int64)
    tmp37 = tmp33 < tmp36
    tmp38 = tmp35 & tmp37
    tmp39 = tmp38 & tmp31
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp39, tmp40, tmp41)
    tmp43 = (x1).to(tl.int64)
    tmp44 = (tmp43).to(tl.int64)
    tmp45 = tmp44 < tmp34
    tmp46 = tmp45 & tmp31
    tmp47 = (x0).to(tl.int64)
    tmp48 = (tmp47).to(tl.int64)
    tmp49 = tl.full([1], 21, tl.int64)
    tmp50 = tmp48 < tmp49
    tmp51 = tmp50 & tmp46
    tmp52 = tl.full([1], 0.0, tl.float32)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp51, tmp52, tmp53)
    tmp55 = tl.full([1], 0.0, tl.float32)
    tmp56 = tl.where(tmp50, tmp54, tmp55)
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp46, tmp56, tmp57)
    tmp59 = tl.full([1], 0.0, tl.float32)
    tmp60 = tl.where(tmp45, tmp58, tmp59)
    tmp61 = tl.where(tmp38, tmp42, tmp60)
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp31, tmp61, tmp62)
    tmp64 = tmp33 < tmp34
    tmp65 = tmp64 & tmp31
    tmp66 = tl.full([1], 0.0, tl.float32)
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp65, tmp66, tmp67)
    tmp69 = tl.where(tmp64, tmp68, tmp59)
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp31, tmp69, tmp70)
    tmp72 = tl.full([1], 0.0, tl.float32)
    tmp73 = tl.where(tmp30, tmp71, tmp72)
    tmp74 = tl.where(tmp30, tmp63, tmp73)
    tmp75 = tl.where(tmp22, tmp26, tmp74)
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp18, tmp75, tmp76)
    tmp78 = tmp20 >= tmp29
    tmp79 = tmp20 < tmp21
    tmp80 = tmp78 & tmp79
    tmp81 = tmp80 & tmp18
    tmp82 = tl.full([1], 1.0, tl.float32)
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp81, tmp82, tmp83)
    tmp85 = tl.where(tmp80, tmp84, tmp73)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp18, tmp85, tmp86)
    tmp88 = tmp20 < tmp29
    tmp89 = tmp88 & tmp18
    tmp90 = tl.full([1], 0.0, tl.float32)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp89, tmp90, tmp91)
    tmp93 = tl.where(tmp88, tmp92, tmp72)
    tmp94 = tl.full(tmp93.shape, 0.0, tmp93.dtype)
    tmp95 = tl.where(tmp18, tmp93, tmp94)
    tmp96 = tl.full([1], 0.0, tl.float32)
    tmp97 = tl.where(tmp17, tmp95, tmp96)
    tmp98 = tl.where(tmp17, tmp87, tmp97)
    tmp99 = tl.where(tmp17, tmp77, tmp98)
    tmp100 = tl.where(tmp10, tmp14, tmp99)
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp6, tmp100, tmp101)
    tmp103 = tmp1 < tmp2
    tmp104 = (x0).to(tl.int64)
    tmp105 = (tmp104).to(tl.int64)
    tmp106 = tl.full([1], 25, tl.int64)
    tmp107 = tmp105 >= tmp106
    tmp108 = tmp107 & tmp103
    tmp109 = tl.full([1], 2.0, tl.float32)
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp108, tmp109, tmp110)
    tmp112 = (x1).to(tl.int64)
    tmp113 = (tmp112).to(tl.int64)
    tmp114 = tl.full([1], 21, tl.int64)
    tmp115 = tmp113 < tmp114
    tmp116 = tmp115 & tmp103
    tmp117 = (x0).to(tl.int64)
    tmp118 = (tmp117).to(tl.int64)
    tmp119 = tl.full([1], 21, tl.int64)
    tmp120 = tmp118 >= tmp119
    tmp121 = tl.full([1], 25, tl.int64)
    tmp122 = tmp118 < tmp121
    tmp123 = tmp120 & tmp122
    tmp124 = tmp123 & tmp116
    tmp125 = tl.full([1], 1.0, tl.float32)
    tmp126 = tl.full(tmp125.shape, 0.0, tmp125.dtype)
    tmp127 = tl.where(tmp124, tmp125, tmp126)
    tmp128 = (x1).to(tl.int64)
    tmp129 = (tmp128).to(tl.int64)
    tmp130 = tmp129 < tmp119
    tmp131 = tmp130 & tmp116
    tmp132 = (x0).to(tl.int64)
    tmp133 = (tmp132).to(tl.int64)
    tmp134 = tl.full([1], 21, tl.int64)
    tmp135 = tmp133 < tmp134
    tmp136 = tmp135 & tmp131
    tmp137 = tl.full([1], 0.0, tl.float32)
    tmp138 = tl.full(tmp137.shape, 0.0, tmp137.dtype)
    tmp139 = tl.where(tmp136, tmp137, tmp138)
    tmp140 = tl.full([1], 0.0, tl.float32)
    tmp141 = tl.where(tmp135, tmp139, tmp140)
    tmp142 = tl.full(tmp141.shape, 0.0, tmp141.dtype)
    tmp143 = tl.where(tmp131, tmp141, tmp142)
    tmp144 = tl.full([1], 0.0, tl.float32)
    tmp145 = tl.where(tmp130, tmp143, tmp144)
    tmp146 = tl.where(tmp123, tmp127, tmp145)
    tmp147 = tl.full(tmp146.shape, 0.0, tmp146.dtype)
    tmp148 = tl.where(tmp116, tmp146, tmp147)
    tmp149 = tmp118 < tmp119
    tmp150 = tmp149 & tmp116
    tmp151 = tl.full([1], 0.0, tl.float32)
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp150, tmp151, tmp152)
    tmp154 = tl.where(tmp149, tmp153, tmp144)
    tmp155 = tl.full(tmp154.shape, 0.0, tmp154.dtype)
    tmp156 = tl.where(tmp116, tmp154, tmp155)
    tmp157 = tl.full([1], 0.0, tl.float32)
    tmp158 = tl.where(tmp115, tmp156, tmp157)
    tmp159 = tl.where(tmp115, tmp148, tmp158)
    tmp160 = tl.where(tmp107, tmp111, tmp159)
    tmp161 = tl.full(tmp160.shape, 0.0, tmp160.dtype)
    tmp162 = tl.where(tmp103, tmp160, tmp161)
    tmp163 = tmp105 >= tmp114
    tmp164 = tmp105 < tmp106
    tmp165 = tmp163 & tmp164
    tmp166 = tmp165 & tmp103
    tmp167 = tl.full([1], 1.0, tl.float32)
    tmp168 = tl.full(tmp167.shape, 0.0, tmp167.dtype)
    tmp169 = tl.where(tmp166, tmp167, tmp168)
    tmp170 = tl.where(tmp165, tmp169, tmp158)
    tmp171 = tl.full(tmp170.shape, 0.0, tmp170.dtype)
    tmp172 = tl.where(tmp103, tmp170, tmp171)
    tmp173 = tmp105 < tmp114
    tmp174 = tmp173 & tmp103
    tmp175 = tl.full([1], 0.0, tl.float32)
    tmp176 = tl.full(tmp175.shape, 0.0, tmp175.dtype)
    tmp177 = tl.where(tmp174, tmp175, tmp176)
    tmp178 = tl.where(tmp173, tmp177, tmp157)
    tmp179 = tl.full(tmp178.shape, 0.0, tmp178.dtype)
    tmp180 = tl.where(tmp103, tmp178, tmp179)
    tmp181 = tl.full([1], 0.0, tl.float32)
    tmp182 = tl.where(tmp103, tmp180, tmp181)
    tmp183 = tl.where(tmp103, tmp172, tmp182)
    tmp184 = tl.where(tmp103, tmp162, tmp183)
    tmp185 = tl.where(tmp6, tmp102, tmp184)
    tmp186 = tmp8 >= tmp9
    tmp187 = tl.full([1], 25, tl.int64)
    tmp188 = tmp8 < tmp187
    tmp189 = tmp186 & tmp188
    tmp190 = tmp189 & tmp6
    tmp191 = tl.full([1], 4.0, tl.float32)
    tmp192 = tl.full(tmp191.shape, 0.0, tmp191.dtype)
    tmp193 = tl.where(tmp190, tmp191, tmp192)
    tmp194 = tl.where(tmp189, tmp193, tmp185)
    tmp195 = tl.full(tmp194.shape, 0.0, tmp194.dtype)
    tmp196 = tl.where(tmp6, tmp194, tmp195)
    tmp197 = tl.where(tmp6, tmp196, tmp185)
    tmp198 = tmp1 >= tmp4
    tmp199 = (x0).to(tl.int64)
    tmp200 = (tmp199).to(tl.int64)
    tmp201 = tl.full([1], 25, tl.int64)
    tmp202 = tmp200 >= tmp201
    tmp203 = tmp202 & tmp198
    tmp204 = tl.full([1], 8.0, tl.float32)
    tmp205 = tl.full(tmp204.shape, 0.0, tmp204.dtype)
    tmp206 = tl.where(tmp203, tmp204, tmp205)
    tmp207 = (x1).to(tl.int64)
    tmp208 = (tmp207).to(tl.int64)
    tmp209 = tmp208 >= tmp201
    tmp210 = tmp209 & tmp198
    tmp211 = (x0).to(tl.int64)
    tmp212 = (tmp211).to(tl.int64)
    tmp213 = tl.full([1], 21, tl.int64)
    tmp214 = tmp212 >= tmp213
    tmp215 = tl.full([1], 25, tl.int64)
    tmp216 = tmp212 < tmp215
    tmp217 = tmp214 & tmp216
    tmp218 = tmp217 & tmp210
    tmp219 = tl.full([1], 7.0, tl.float32)
    tmp220 = tl.full(tmp219.shape, 0.0, tmp219.dtype)
    tmp221 = tl.where(tmp218, tmp219, tmp220)
    tmp222 = (x1).to(tl.int64)
    tmp223 = (tmp222).to(tl.int64)
    tmp224 = tmp223 >= tmp215
    tmp225 = tmp224 & tmp210
    tmp226 = (x0).to(tl.int64)
    tmp227 = (tmp226).to(tl.int64)
    tmp228 = tl.full([1], 21, tl.int64)
    tmp229 = tmp227 < tmp228
    tmp230 = tmp229 & tmp225
    tmp231 = tl.full([1], 6.0, tl.float32)
    tmp232 = tl.full(tmp231.shape, 0.0, tmp231.dtype)
    tmp233 = tl.where(tmp230, tmp231, tmp232)
    tmp234 = (x1).to(tl.int64)
    tmp235 = (tmp234).to(tl.int64)
    tmp236 = tmp235 >= tmp228
    tmp237 = tl.full([1], 25, tl.int64)
    tmp238 = tmp235 < tmp237
    tmp239 = tmp236 & tmp238
    tmp240 = tmp239 & tmp225
    tmp241 = (x0).to(tl.int64)
    tmp242 = (tmp241).to(tl.int64)
    tmp243 = tl.full([1], 25, tl.int64)
    tmp244 = tmp242 >= tmp243
    tmp245 = tmp244 & tmp240
    tmp246 = tl.full([1], 5.0, tl.float32)
    tmp247 = tl.full(tmp246.shape, 0.0, tmp246.dtype)
    tmp248 = tl.where(tmp245, tmp246, tmp247)
    tmp249 = tl.where(tmp244, tmp248, tmp197)
    tmp250 = tl.full(tmp249.shape, 0.0, tmp249.dtype)
    tmp251 = tl.where(tmp240, tmp249, tmp250)
    tmp252 = tl.where(tmp239, tmp251, tmp197)
    tmp253 = tl.where(tmp229, tmp233, tmp252)
    tmp254 = tl.full(tmp253.shape, 0.0, tmp253.dtype)
    tmp255 = tl.where(tmp225, tmp253, tmp254)
    tmp256 = tmp223 >= tmp213
    tmp257 = tmp223 < tmp215
    tmp258 = tmp256 & tmp257
    tmp259 = tmp258 & tmp210
    tmp260 = (x0).to(tl.int64)
    tmp261 = (tmp260).to(tl.int64)
    tmp262 = tl.full([1], 25, tl.int64)
    tmp263 = tmp261 >= tmp262
    tmp264 = tmp263 & tmp259
    tmp265 = tl.full([1], 5.0, tl.float32)
    tmp266 = tl.full(tmp265.shape, 0.0, tmp265.dtype)
    tmp267 = tl.where(tmp264, tmp265, tmp266)
    tmp268 = tl.where(tmp263, tmp267, tmp197)
    tmp269 = tl.full(tmp268.shape, 0.0, tmp268.dtype)
    tmp270 = tl.where(tmp259, tmp268, tmp269)
    tmp271 = tl.where(tmp258, tmp270, tmp197)
    tmp272 = tl.where(tmp224, tmp255, tmp271)
    tmp273 = tl.where(tmp217, tmp221, tmp272)
    tmp274 = tl.full(tmp273.shape, 0.0, tmp273.dtype)
    tmp275 = tl.where(tmp210, tmp273, tmp274)
    tmp276 = tmp212 < tmp213
    tmp277 = tmp276 & tmp210
    tmp278 = tl.full([1], 6.0, tl.float32)
    tmp279 = tl.full(tmp278.shape, 0.0, tmp278.dtype)
    tmp280 = tl.where(tmp277, tmp278, tmp279)
    tmp281 = tl.where(tmp276, tmp280, tmp271)
    tmp282 = tl.full(tmp281.shape, 0.0, tmp281.dtype)
    tmp283 = tl.where(tmp210, tmp281, tmp282)
    tmp284 = tl.full([1], 21, tl.int64)
    tmp285 = tmp208 >= tmp284
    tmp286 = tmp208 < tmp201
    tmp287 = tmp285 & tmp286
    tmp288 = tmp287 & tmp198
    tmp289 = (x0).to(tl.int64)
    tmp290 = (tmp289).to(tl.int64)
    tmp291 = tl.full([1], 25, tl.int64)
    tmp292 = tmp290 >= tmp291
    tmp293 = tmp292 & tmp288
    tmp294 = tl.full([1], 5.0, tl.float32)
    tmp295 = tl.full(tmp294.shape, 0.0, tmp294.dtype)
    tmp296 = tl.where(tmp293, tmp294, tmp295)
    tmp297 = tl.where(tmp292, tmp296, tmp197)
    tmp298 = tl.full(tmp297.shape, 0.0, tmp297.dtype)
    tmp299 = tl.where(tmp288, tmp297, tmp298)
    tmp300 = tl.where(tmp287, tmp299, tmp197)
    tmp301 = tl.where(tmp209, tmp283, tmp300)
    tmp302 = tl.where(tmp209, tmp275, tmp301)
    tmp303 = tl.where(tmp202, tmp206, tmp302)
    tmp304 = tl.full(tmp303.shape, 0.0, tmp303.dtype)
    tmp305 = tl.where(tmp198, tmp303, tmp304)
    tmp306 = tmp200 >= tmp284
    tmp307 = tmp200 < tmp201
    tmp308 = tmp306 & tmp307
    tmp309 = tmp308 & tmp198
    tmp310 = tl.full([1], 7.0, tl.float32)
    tmp311 = tl.full(tmp310.shape, 0.0, tmp310.dtype)
    tmp312 = tl.where(tmp309, tmp310, tmp311)
    tmp313 = tl.where(tmp308, tmp312, tmp301)
    tmp314 = tl.full(tmp313.shape, 0.0, tmp313.dtype)
    tmp315 = tl.where(tmp198, tmp313, tmp314)
    tmp316 = tmp200 < tmp284
    tmp317 = tmp316 & tmp198
    tmp318 = tl.full([1], 6.0, tl.float32)
    tmp319 = tl.full(tmp318.shape, 0.0, tmp318.dtype)
    tmp320 = tl.where(tmp317, tmp318, tmp319)
    tmp321 = tl.where(tmp316, tmp320, tmp300)
    tmp322 = tl.full(tmp321.shape, 0.0, tmp321.dtype)
    tmp323 = tl.where(tmp198, tmp321, tmp322)
    tmp324 = tmp8 >= tmp187
    tmp325 = tmp324 & tmp6
    tmp326 = tl.full([1], 5.0, tl.float32)
    tmp327 = tl.full(tmp326.shape, 0.0, tmp326.dtype)
    tmp328 = tl.where(tmp325, tmp326, tmp327)
    tmp329 = tl.where(tmp324, tmp328, tmp197)
    tmp330 = tl.full(tmp329.shape, 0.0, tmp329.dtype)
    tmp331 = tl.where(tmp6, tmp329, tmp330)
    tmp332 = tl.where(tmp6, tmp331, tmp197)
    tmp333 = tl.where(tmp198, tmp323, tmp332)
    tmp334 = tl.where(tmp198, tmp315, tmp333)
    tmp335 = tl.where(tmp198, tmp305, tmp334)
    tl.store(in_out_ptr0 + (x2), tmp335, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gh/cghsaf6oirplnuqyr6jpprdb5n7zae6hcbv7okzcqhewgys6wwz4.py
# Topologically Sorted Source Nodes: [attn_15, relative_position_bias_9, relative_position_bias_10, permute_14, contiguous_6, relative_position_bias_11, attn_16, attn_17, setitem_14, setitem_15, setitem_16, setitem_17, attn_mask_7, unsqueeze_8, unsqueeze_9, attn_mask_8, eq_1, attn_mask_9, ne_1, masked_fill_2, unsqueeze_10, unsqueeze_11, attn_18, attn_19, attn_20], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_15 => view_79
#   attn_16 => add_37
#   attn_17 => view_84
#   attn_18 => add_38
#   attn_19 => view_85
#   attn_20 => div_3, exp_default_8, sub_tensor_8
#   attn_mask_7 => clone_27, permute_40, view_82, view_83
#   attn_mask_8 => sub_13
#   attn_mask_9 => full_default_21, where_3
#   contiguous_6 => clone_23
#   eq_1 => eq_1
#   masked_fill_2 => full_default_20, where_2
#   ne_1 => ne_1
#   permute_14 => permute_34
#   relative_position_bias_10 => view_71
#   relative_position_bias_11 => unsqueeze_7
#   relative_position_bias_9 => index_7
#   setitem_14 => full_default_16
#   setitem_15 => full_default_17
#   setitem_16 => full_default_18
#   setitem_17 => full_default_19
#   unsqueeze_10 => unsqueeze_10
#   unsqueeze_11 => unsqueeze_11
#   unsqueeze_8 => unsqueeze_8
#   unsqueeze_9 => unsqueeze_9
# Graph fragment:
#   %bmm_6 : Tensor "f32[96, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_6]
#   %arg53_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg53_1]
#   %arg52_1 : Tensor "f32[169, 6][6, 1]cuda:0" = PlaceHolder[target=arg52_1]
#   %clone_27 : Tensor "f32[4, 4, 7, 7][196, 7, 28, 1]cuda:0" = PlaceHolder[target=clone_27]
#   %add_38 : Tensor "f32[1, 16, 6, 49, 49][233472, 14592, 2432, 49, 1]cuda:0" = PlaceHolder[target=add_38]
#   %getitem_74 : Tensor "f32[16, 6, 49, 1][294, 49, 1, 4704]cuda:0" = PlaceHolder[target=getitem_74]
#   %getitem_75 : Tensor "f32[16, 6, 49, 1][294, 49, 1, 4704]cuda:0" = PlaceHolder[target=getitem_75]
#   %view_79 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_6, [16, 6, 49, 49]), kwargs = {})
#   %index_7 : Tensor "f32[2401, 6][6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg52_1, [%arg53_1]), kwargs = {})
#   %view_71 : Tensor "f32[49, 49, 6][294, 6, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_7, [49, 49, -1]), kwargs = {})
#   %permute_34 : Tensor "f32[6, 49, 49][1, 294, 6]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_71, [2, 0, 1]), kwargs = {})
#   %clone_23 : Tensor "f32[6, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_34,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_7 : Tensor "f32[1, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_23, 0), kwargs = {})
#   %add_37 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_79, %unsqueeze_7), kwargs = {})
#   %view_84 : Tensor "f32[1, 16, 6, 49, 49][230496, 14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_37, [1, 16, 6, 49, 49]), kwargs = {})
#   %full_default_16 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_14 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_27, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_28 : Tensor "f32[4, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_14, %full_default_16, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_29 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_27, %slice_scatter_default_28, 0, -7, -3), kwargs = {})
#   %full_default_17 : Tensor "f32[3, 21][21, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 21], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_15 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_29, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_30 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_15, %full_default_17, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_31 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_29, %slice_scatter_default_30, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_18 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_16 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_31, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_32 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_16, %full_default_18, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_33 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_31, %slice_scatter_default_32, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_19 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_17 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_33, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_34 : Tensor "f32[3, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_17, %full_default_19, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_35 : Tensor "f32[28, 28][28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_33, %slice_scatter_default_34, 0, -3, 9223372036854775807), kwargs = {})
#   %view_82 : Tensor "f32[4, 7, 4, 7][196, 28, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_35, [4, 7, 4, 7]), kwargs = {})
#   %permute_40 : Tensor "f32[4, 4, 7, 7][196, 7, 28, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_82, [0, 2, 1, 3]), kwargs = {})
#   %clone_27 : Tensor "f32[4, 4, 7, 7][196, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_40,), kwargs = {memory_format: torch.contiguous_format})
#   %view_83 : Tensor "f32[16, 49][49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_27, [16, 49]), kwargs = {})
#   %unsqueeze_8 : Tensor "f32[16, 1, 49][49, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_83, 1), kwargs = {})
#   %unsqueeze_9 : Tensor "f32[16, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_83, 2), kwargs = {})
#   %sub_13 : Tensor "f32[16, 49, 49][2401, 49, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_8, %unsqueeze_9), kwargs = {})
#   %eq_1 : Tensor "b8[16, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sub_13, 0), kwargs = {})
#   %full_default_21 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %ne_1 : Tensor "b8[16, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_13, 0), kwargs = {})
#   %full_default_20 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -100.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_2 : Tensor "f32[16, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_1, %full_default_20, %sub_13), kwargs = {})
#   %where_3 : Tensor "f32[16, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_1, %full_default_21, %where_2), kwargs = {})
#   %unsqueeze_10 : Tensor "f32[16, 1, 49, 49][2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_3, 1), kwargs = {})
#   %unsqueeze_11 : Tensor "f32[1, 16, 1, 49, 49][38416, 2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_10, 0), kwargs = {})
#   %add_38 : Tensor "f32[1, 16, 6, 49, 49][230496, 14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_84, %unsqueeze_11), kwargs = {})
#   %view_85 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_38, [-1, 6, 49, 49]), kwargs = {})
#   %prepare_softmax_online_default_8 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_85, -1), kwargs = {})
#   %sub_tensor_8 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_85, %getitem_74), kwargs = {})
#   %exp_default_8 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_8,), kwargs = {})
#   %div_3 : Tensor "f32[16, 6, 49, 49][14406, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_8, %getitem_75), kwargs = {})
#   return %add_38,%getitem_74,%getitem_75,%expand_14
triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_27 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_27', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 8192, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_27', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 3136, 'r0_': 2788296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_27(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 4704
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
    r0_3 = r0_index
    x5 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 6)
    x2 = xindex // 294
    x4 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (7*((x2 % 4)) + 28*(r0_3 // 7) + 196*(x2 // 4) + ((r0_3 % 7))), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (7*((x2 % 4)) + 28*(x0 // 7) + 196*(x2 // 4) + ((x0 % 7))), xmask, eviction_policy='evict_last')
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 6*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tl.full([1, 1], 0.0, tl.float32)
    tmp13 = tmp11 == tmp12
    tmp14 = tmp11 != tmp12
    tmp15 = tl.full([1, 1], -100.0, tl.float32)
    tmp16 = tl.where(tmp14, tmp15, tmp11)
    tmp17 = tl.where(tmp13, tmp12, tmp16)
    tmp18 = tmp8 + tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(r0_mask & xmask, tmp21, float("-inf"))
    tmp24 = triton_helpers.fmax2(tmp23, 1)[:, None].to(tl.float32)
    tmp25 = tmp19 - tmp24
    tmp26 = libdevice.exp(tmp25)
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
    tmp29 = tl.where(r0_mask & xmask, tmp27, 0)
    tmp30 = tl.sum(tmp29, 1)[:, None].to(tl.float32)
    tmp31 = tmp18 - tmp24
    tmp32 = libdevice.exp(tmp31)
    tmp33 = (tmp32 / tmp30)
    tl.store(in_out_ptr0 + (r0_3 + 49*x0 + 2432*x4), tmp33, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/a7/ca7zgaclmkykt5a4dqjkxrjsiw5idwyl34lfj5ycrpej2irkirw5.py
# Topologically Sorted Source Nodes: [x_44, x_46, permute_18, x_47, x_48, x_50, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_9 => add_42, add_43, mul_31, mul_32, rsqrt_9, sub_15, var_mean_9
#   permute_18 => permute_43
#   x_44 => add_tensor_32, view_91
#   x_46 => view_92
#   x_47 => clone_30, view_93
#   x_48 => add_39, add_40, fmod_6, fmod_7, index_10, index_11, iota_6, iota_7
#   x_50 => add_41
# Graph fragment:
#   %add_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0" = PlaceHolder[target=add_32]
#   %arg57_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %mm_default_32 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_32]
#   %getitem_19 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=getitem_19]
#   %buf105 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 784]cuda:0" = PlaceHolder[target=buf105]
#   %arg58_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %arg59_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg59_1]
#   %add_tensor_32 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg57_1, %mm_default_32), kwargs = {})
#   %view_91 : Tensor "f32[16, 49, 192][9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_32, [16, 49, 192]), kwargs = {})
#   %view_92 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_91, [1, 4, 4, 7, 7, 192]), kwargs = {})
#   %permute_43 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 1344, 9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_92, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_30 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_43,), kwargs = {memory_format: torch.contiguous_format})
#   %view_93 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_30, [1, 28, 28, 192]), kwargs = {})
#   %iota_6 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_39 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_6, 25), kwargs = {})
#   %fmod_6 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_39, 28), kwargs = {})
#   %index_10 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_93, [None, %fmod_6]), kwargs = {})
#   %iota_7 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_40 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_7, 25), kwargs = {})
#   %fmod_7 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_40, 28), kwargs = {})
#   %index_11 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_10, [None, None, %fmod_7]), kwargs = {})
#   %add_41 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_32, %index_11), kwargs = {})
#   %var_mean_9 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_41, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_15 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_41, %getitem_19), kwargs = {})
#   %add_42 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_18, 1e-05), kwargs = {})
#   %rsqrt_9 : Tensor "f32[1, 28, 28, 1][784, 28, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_31 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_15, %rsqrt_9), kwargs = {})
#   %mul_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_31, %arg58_1), kwargs = {})
#   %add_43 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_32, %arg59_1), kwargs = {})
#   return %getitem_19,%buf105,%add_43
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_28 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_28', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_28', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2410752}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_28(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 28)
    x1 = xindex // 28
    tmp0 = tl.load(in_ptr0 + (r0_2 + 192*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 192*(((25 + x0) % 7)) + 1344*(((25 + x1) % 7)) + 9408*((((25 + x0) // 7) % 4)) + 37632*((((25 + x1) // 7) % 4))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 192.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 192*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3a/c3abkadgqea7kthz4xhviha7llcgpzdlsqzrcbaz6hsvrjttijod.py
# Topologically Sorted Source Nodes: [x_44, x_46, permute_18, x_47, x_48, x_50, input_22, x_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
# Source node to ATen node mapping:
#   input_22 => add_tensor_30, view_97
#   permute_18 => permute_43
#   x_44 => add_tensor_32, view_91
#   x_46 => view_92
#   x_47 => clone_30, view_93
#   x_48 => add_39, add_40, fmod_6, fmod_7, index_10, index_11, iota_6, iota_7
#   x_50 => add_41
#   x_51 => add_45
# Graph fragment:
#   %add_32 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0" = PlaceHolder[target=add_32]
#   %arg57_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg57_1]
#   %mm_default_32 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_32]
#   %arg63_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg63_1]
#   %mm_default_30 : Tensor "f32[784, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_30]
#   %add_tensor_32 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg57_1, %mm_default_32), kwargs = {})
#   %view_91 : Tensor "f32[16, 49, 192][9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_32, [16, 49, 192]), kwargs = {})
#   %view_92 : Tensor "f32[1, 4, 4, 7, 7, 192][150528, 37632, 9408, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_91, [1, 4, 4, 7, 7, 192]), kwargs = {})
#   %permute_43 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 1344, 9408, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_92, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_30 : Tensor "f32[1, 4, 7, 4, 7, 192][150528, 37632, 5376, 1344, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_43,), kwargs = {memory_format: torch.contiguous_format})
#   %view_93 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_30, [1, 28, 28, 192]), kwargs = {})
#   %iota_6 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_39 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_6, 25), kwargs = {})
#   %fmod_6 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_39, 28), kwargs = {})
#   %index_10 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_93, [None, %fmod_6]), kwargs = {})
#   %iota_7 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (28,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_40 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_7, 25), kwargs = {})
#   %fmod_7 : Tensor "i64[28][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_40, 28), kwargs = {})
#   %index_11 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_10, [None, None, %fmod_7]), kwargs = {})
#   %add_41 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_32, %index_11), kwargs = {})
#   %add_tensor_30 : Tensor "f32[784, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg63_1, %mm_default_30), kwargs = {})
#   %view_97 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_30, [1, 28, 28, 192]), kwargs = {})
#   %add_45 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_41, %view_97), kwargs = {})
#   return %add_45
triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_29 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_29', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_29', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3012096}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_29(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 150528
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 192)
    x1 = ((xindex // 192) % 28)
    x2 = xindex // 5376
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0 + 192*(((25 + x1) % 7)) + 1344*(((25 + x2) % 7)) + 9408*((((25 + x1) // 7) % 4)) + 37632*((((25 + x2) // 7) % 4))), xmask)
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x3), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zs/czsfqnm34od2m6uaqwog3oqtv57dteoyd65yawlikhs3dfqdp47u.py
# Topologically Sorted Source Nodes: [x0_1, x1_1, x2_1, x3_1, x_53, x_54], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x0_1 => slice_147, slice_148
#   x1_1 => slice_149, slice_150
#   x2_1 => slice_151, slice_152
#   x3_1 => slice_153, slice_154
#   x_53 => cat_1
#   x_54 => add_46, add_47, mul_36, mul_37, rsqrt_10, sub_16, var_mean_10
# Graph fragment:
#   %add_45 : Tensor "f32[1, 28, 28, 192][150528, 5376, 192, 1]cuda:0" = PlaceHolder[target=add_45]
#   %getitem_21 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf113 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf113]
#   %mul_36 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0" = PlaceHolder[target=mul_36]
#   %arg64_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg64_1]
#   %arg65_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg65_1]
#   %slice_147 : Tensor "f32[1, 14, 28, 192][150528, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_45, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_148 : Tensor "f32[1, 14, 14, 192][150528, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_147, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_149 : Tensor "f32[1, 14, 28, 192][150528, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_45, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_150 : Tensor "f32[1, 14, 14, 192][150528, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_149, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_151 : Tensor "f32[1, 14, 28, 192][150528, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_45, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_152 : Tensor "f32[1, 14, 14, 192][150528, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_151, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_153 : Tensor "f32[1, 14, 28, 192][150528, 10752, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_45, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_154 : Tensor "f32[1, 14, 14, 192][150528, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_153, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %cat_1 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_148, %slice_150, %slice_152, %slice_154], -1), kwargs = {})
#   %var_mean_10 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_1, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_16 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_1, %getitem_21), kwargs = {})
#   %add_46 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-05), kwargs = {})
#   %rsqrt_10 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_46,), kwargs = {})
#   %mul_36 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_16, %rsqrt_10), kwargs = {})
#   %mul_37 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_36, %arg64_1), kwargs = {})
#   %add_47 : Tensor "f32[1, 14, 14, 768][150528, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_37, %arg65_1), kwargs = {})
#   return %getitem_21,%buf113,%mul_36,%add_47
triton_per_fused_cat_native_layer_norm_slice_30 = async_compile.triton('triton_per_fused_cat_native_layer_norm_slice_30', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 1024},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_cat_native_layer_norm_slice_30', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 3618816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_cat_native_layer_norm_slice_30(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 196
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
    r0_2 = r0_index
    x0 = (xindex % 14)
    x1 = xindex // 14
    x3 = xindex
    tmp47 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp49 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp0 = (r0_2).to(tl.int32)
    tmp1 = tl.full([1, 1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (r0_2).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1, 1], 192, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (384*x0 + 10752*x1 + (r0_2)), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp4 >= tmp5
    tmp9 = tl.full([1, 1], 384, tl.int64)
    tmp10 = tmp4 < tmp9
    tmp11 = tmp8 & tmp10
    tmp12 = tl.load(in_ptr0 + (5376 + 384*x0 + 10752*x1 + ((-192) + r0_2)), r0_mask & tmp11 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp4 >= tmp9
    tmp14 = tl.full([1, 1], 576, tl.int64)
    tmp15 = tmp4 < tmp14
    tmp16 = tmp13 & tmp15
    tmp17 = tl.load(in_ptr0 + (192 + 384*x0 + 10752*x1 + ((-384) + r0_2)), r0_mask & tmp16 & xmask, eviction_policy='evict_last', other=0.0)
    tmp18 = tmp0 >= tmp14
    tmp19 = tl.full([1, 1], 768, tl.int64)
    tmp20 = tmp0 < tmp19
    tmp21 = tl.load(in_ptr0 + (5568 + 384*x0 + 10752*x1 + ((-576) + r0_2)), r0_mask & tmp18 & xmask, eviction_policy='evict_last', other=0.0)
    tmp22 = tl.where(tmp16, tmp17, tmp21)
    tmp23 = tl.where(tmp11, tmp12, tmp22)
    tmp24 = tl.where(tmp6, tmp7, tmp23)
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(r0_mask & xmask, tmp25, 0)
    tmp28 = tl.broadcast_to(tmp25, [XBLOCK, R0_BLOCK])
    tmp30 = tl.where(r0_mask & xmask, tmp28, 0)
    tmp31 = tl.sum(tmp30, 1)[:, None].to(tl.float32)
    tmp32 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp33 = (tmp31 / tmp32)
    tmp34 = tmp25 - tmp33
    tmp35 = tmp34 * tmp34
    tmp36 = tl.broadcast_to(tmp35, [XBLOCK, R0_BLOCK])
    tmp38 = tl.where(r0_mask & xmask, tmp36, 0)
    tmp39 = tl.sum(tmp38, 1)[:, None].to(tl.float32)
    tmp40 = tmp24 - tmp33
    tmp41 = tl.full([1, 1], 768.0, tl.float32)
    tmp42 = (tmp39 / tmp41)
    tmp43 = tl.full([1, 1], 1e-05, tl.float32)
    tmp44 = tmp42 + tmp43
    tmp45 = libdevice.rsqrt(tmp44)
    tmp46 = tmp40 * tmp45
    tmp48 = tmp46 * tmp47
    tmp50 = tmp48 + tmp49
    tl.store(in_out_ptr0 + (r0_2 + 768*x3), tmp50, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ak/cak34rmps7nkjuhjfysyxoylvsag7gr54sluusw7zqqgijrqcrgw.py
# Topologically Sorted Source Nodes: [x_55, layer_norm_11, x_57, permute_20, x_58], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   layer_norm_11 => add_48, add_49, mul_38, mul_39, rsqrt_11, sub_17, var_mean_11
#   permute_20 => permute_48
#   x_55 => view_99
#   x_57 => view_101
#   x_58 => clone_32
# Graph fragment:
#   %mm_1 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %getitem_23 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_23]
#   %buf119 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf119]
#   %arg67_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg67_1]
#   %arg68_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg68_1]
#   %view_99 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 14, 14, 384]), kwargs = {})
#   %var_mean_11 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_99, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_17 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_99, %getitem_23), kwargs = {})
#   %add_48 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_22, 1e-05), kwargs = {})
#   %rsqrt_11 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_48,), kwargs = {})
#   %mul_38 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_17, %rsqrt_11), kwargs = {})
#   %mul_39 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_38, %arg67_1), kwargs = {})
#   %add_49 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_39, %arg68_1), kwargs = {})
#   %view_101 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_49, [1, 2, 7, 2, 7, 384]), kwargs = {})
#   %permute_48 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 2688, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_101, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_32 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_48,), kwargs = {memory_format: torch.contiguous_format})
#   return %getitem_23,%buf119,%clone_32
triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_31 = async_compile.triton('triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_31', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_31', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1207296}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_31(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    x2 = (xindex % 7)
    x3 = ((xindex // 7) % 2)
    x4 = ((xindex // 14) % 7)
    x5 = xindex // 98
    tmp0 = tl.load(in_ptr0 + (r0_1 + 384*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 384.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 384*x2 + 2688*x4 + 18816*x3 + 37632*x5), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/el/celnwqjlykndpuihk5wyo3g6qawrzs4w3htfpul355bkwww5vjf4.py
# Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, q_8, q_9, attn_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
# Source node to ATen node mapping:
#   attn_22 => clone_33
#   q_8 => select_12
#   q_9 => mul_40
#   qkv_8 => add_tensor_29, view_104
#   qkv_9 => permute_50
#   reshape_19 => view_105
# Graph fragment:
#   %arg73_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_29 : Tensor "f32[196, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_tensor_29 : Tensor "f32[196, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_29), kwargs = {})
#   %view_104 : Tensor "f32[4, 49, 1152][56448, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [4, 49, 1152]), kwargs = {})
#   %view_105 : Tensor "f32[4, 49, 3, 12, 32][56448, 1152, 384, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_104, [4, 49, 3, 12, 32]), kwargs = {})
#   %permute_50 : Tensor "f32[3, 4, 12, 49, 32][384, 56448, 32, 1152, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_105, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_12 : Tensor "f32[4, 12, 49, 32][56448, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_50, 0, 0), kwargs = {})
#   %mul_40 : Tensor "f32[4, 12, 49, 32][18816, 32, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_12, 0.1767766952966369), kwargs = {})
#   %clone_33 : Tensor "f32[4, 12, 49, 32][18816, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_16,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_33
triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 904704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 12)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 18816
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (x0 + 32*x2 + 1152*x1 + 56448*x3), xmask)
    tmp2 = tmp0 + tmp1
    tmp3 = tl.full([1], 0.1767766952966369, tl.float32)
    tmp4 = tmp2 * tmp3
    tl.store(out_ptr0 + (x4), tmp4, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cq/ccqmbs4appfr66xty3ag3q6t3574fgcciynbh6qt2c3dvzgdhkji.py
# Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, k_4, transpose_8, attn_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   attn_22 => clone_34
#   k_4 => select_13
#   qkv_8 => add_tensor_29, view_104
#   qkv_9 => permute_50
#   reshape_19 => view_105
#   transpose_8 => permute_51
# Graph fragment:
#   %arg73_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_29 : Tensor "f32[196, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_tensor_29 : Tensor "f32[196, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_29), kwargs = {})
#   %view_104 : Tensor "f32[4, 49, 1152][56448, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [4, 49, 1152]), kwargs = {})
#   %view_105 : Tensor "f32[4, 49, 3, 12, 32][56448, 1152, 384, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_104, [4, 49, 3, 12, 32]), kwargs = {})
#   %permute_50 : Tensor "f32[3, 4, 12, 49, 32][384, 56448, 32, 1152, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_105, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_13 : Tensor "f32[4, 12, 49, 32][56448, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_50, 0, 1), kwargs = {})
#   %permute_51 : Tensor "f32[4, 12, 32, 49][56448, 32, 1, 1152]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%select_13, [0, 1, 3, 2]), kwargs = {})
#   %clone_34 : Tensor "f32[4, 12, 32, 49][18816, 1568, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_17,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_34
triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'y': 2048, 'x': 64}, tile_hint=TileHint.DEFAULT,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'ynumel': 'i32', 'xnumel': 'i32', 'YBLOCK': 'constexpr', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid2D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'y': 301056, 'x': 603648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33(in_ptr0, in_ptr1, out_ptr0, ynumel, xnumel, YBLOCK : tl.constexpr, XBLOCK : tl.constexpr):
    ynumel = 1536
    xnumel = 49
    yoffset = tl.program_id(1) * YBLOCK
    yindex = yoffset + tl.arange(0, YBLOCK)[:, None]
    ymask = yindex < ynumel
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[None, :]
    xmask = xindex < xnumel
    y0 = (yindex % 384)
    x2 = xindex
    y1 = yindex // 384
    y3 = yindex
    tmp0 = tl.load(in_ptr0 + (384 + y0), ymask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (384 + y0 + 1152*x2 + 56448*y1), xmask & ymask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x2 + 49*y3), tmp2, xmask & ymask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/3j/c3jnv77bxaczljj7vz5nctddvrofkyel62lchuwg3gztwjqjbxcc.py
# Topologically Sorted Source Nodes: [attn_22, relative_position_bias_12, relative_position_bias_13, permute_19, contiguous_8, relative_position_bias_14, attn_23, attn_24], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_22 => view_108
#   attn_23 => add_50
#   attn_24 => div_4, exp_default_7, sub_tensor_7
#   contiguous_8 => clone_31
#   permute_19 => permute_47
#   relative_position_bias_12 => index_12
#   relative_position_bias_13 => view_100
#   relative_position_bias_14 => unsqueeze_12
# Graph fragment:
#   %bmm_8 : Tensor "f32[48, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_8]
#   %arg70_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg70_1]
#   %arg69_1 : Tensor "f32[169, 12][12, 1]cuda:0" = PlaceHolder[target=arg69_1]
#   %getitem_72 : Tensor "f32[4, 12, 49, 1][588, 49, 1, 2368]cuda:0" = PlaceHolder[target=getitem_72]
#   %getitem_73 : Tensor "f32[4, 12, 49, 1][588, 49, 1, 2368]cuda:0" = PlaceHolder[target=getitem_73]
#   %view_108 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_8, [4, 12, 49, 49]), kwargs = {})
#   %index_12 : Tensor "f32[2401, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg69_1, [%arg70_1]), kwargs = {})
#   %view_100 : Tensor "f32[49, 49, 12][588, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_12, [49, 49, -1]), kwargs = {})
#   %permute_47 : Tensor "f32[12, 49, 49][1, 588, 12]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_100, [2, 0, 1]), kwargs = {})
#   %clone_31 : Tensor "f32[12, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_47,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_12 : Tensor "f32[1, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_31, 0), kwargs = {})
#   %add_50 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_108, %unsqueeze_12), kwargs = {})
#   %prepare_softmax_online_default_7 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_50, -1), kwargs = {})
#   %sub_tensor_7 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_50, %getitem_72), kwargs = {})
#   %exp_default_7 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_7,), kwargs = {})
#   %div_4 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_7, %getitem_73), kwargs = {})
#   return %getitem_72,%getitem_73,%expand_18
triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34 = async_compile.triton('triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1402184}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2352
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
    r0_3 = r0_index
    x4 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 12)
    x5 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x4), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 12*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, float("-inf"))
    tmp14 = triton_helpers.fmax2(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp9 - tmp14
    tmp16 = libdevice.exp(tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp8 - tmp14
    tmp22 = libdevice.exp(tmp21)
    tmp23 = (tmp22 / tmp20)
    tl.store(out_ptr2 + (r0_3 + 49*x0 + 2432*x5), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/iu/ciuptlvbtkpelpuhbkbfgllrctnjufb7ro6gzw6ml37fwdi3zbgh.py
# Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, v_4, matmul_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
# Source node to ATen node mapping:
#   matmul_9 => clone_35
#   qkv_8 => add_tensor_29, view_104
#   qkv_9 => permute_50
#   reshape_19 => view_105
#   v_4 => select_14
# Graph fragment:
#   %arg73_1 : Tensor "f32[1152][1]cuda:0" = PlaceHolder[target=arg73_1]
#   %mm_default_29 : Tensor "f32[196, 1152][1152, 1]cuda:0" = PlaceHolder[target=mm_default_29]
#   %add_tensor_29 : Tensor "f32[196, 1152][1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg73_1, %mm_default_29), kwargs = {})
#   %view_104 : Tensor "f32[4, 49, 1152][56448, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_29, [4, 49, 1152]), kwargs = {})
#   %view_105 : Tensor "f32[4, 49, 3, 12, 32][56448, 1152, 384, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_104, [4, 49, 3, 12, 32]), kwargs = {})
#   %permute_50 : Tensor "f32[3, 4, 12, 49, 32][384, 56448, 32, 1152, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_105, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_14 : Tensor "f32[4, 12, 49, 32][56448, 32, 1152, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_50, 0, 2), kwargs = {})
#   %clone_35 : Tensor "f32[4, 12, 49, 32][18816, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_19,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_35
triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 904704}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x2 = ((xindex // 1568) % 12)
    x1 = ((xindex // 32) % 49)
    x3 = xindex // 18816
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (768 + x0 + 32*x2), xmask, eviction_policy='evict_last')
    tmp1 = tl.load(in_ptr1 + (768 + x0 + 32*x2 + 1152*x1 + 56448*x3), xmask)
    tmp2 = tmp0 + tmp1
    tl.store(out_ptr0 + (x4), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/os/cosx77rk4ttlzfqs34ptzali5zrsbf4ngl6dpagjuwfw63eahzzc.py
# Topologically Sorted Source Nodes: [matmul_9, transpose_9, x_59], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_9 => view_111
#   transpose_9 => permute_52
#   x_59 => clone_36
# Graph fragment:
#   %bmm_9 : Tensor "f32[48, 49, 32][1568, 32, 1]cuda:0" = PlaceHolder[target=bmm_9]
#   %view_111 : Tensor "f32[4, 12, 49, 32][18816, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_9, [4, 12, 49, 32]), kwargs = {})
#   %permute_52 : Tensor "f32[4, 49, 12, 32][18816, 32, 1568, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_111, [0, 2, 1, 3]), kwargs = {})
#   %clone_36 : Tensor "f32[4, 49, 12, 32][18816, 384, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_52,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_36
triton_poi_fused_clone_transpose_view_36 = async_compile.triton('triton_poi_fused_clone_transpose_view_36', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_36', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 903168}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_36(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 12)
    x2 = ((xindex // 384) % 49)
    x3 = xindex // 18816
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2 + 1568*x1 + 18816*x3), xmask)
    tl.store(out_ptr0 + (x4), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/fc/cfcihkjduutjlon6ihq2vjvfmhvph2vntbshva3xvonpqel6fvkt.py
# Topologically Sorted Source Nodes: [x_55, x_60, x_62, permute_22, x_63, x_65, layer_norm_12], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_12 => add_52, add_53, mul_41, mul_42, rsqrt_12, sub_19, var_mean_12
#   permute_22 => permute_54
#   x_55 => view_99
#   x_60 => add_tensor_28, view_114
#   x_62 => view_115
#   x_63 => clone_37, view_116
#   x_65 => add_51
# Graph fragment:
#   %mm_1 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %arg74_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %mm_default_28 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_28]
#   %getitem_25 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_25]
#   %buf134 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf134]
#   %arg75_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg75_1]
#   %arg76_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg76_1]
#   %view_99 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 14, 14, 384]), kwargs = {})
#   %add_tensor_28 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg74_1, %mm_default_28), kwargs = {})
#   %view_114 : Tensor "f32[4, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_28, [4, 49, 384]), kwargs = {})
#   %view_115 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_114, [1, 2, 2, 7, 7, 384]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 2688, 18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_115, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_37 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_54,), kwargs = {memory_format: torch.contiguous_format})
#   %view_116 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_37, [1, 14, 14, 384]), kwargs = {})
#   %add_51 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_99, %view_116), kwargs = {})
#   %var_mean_12 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_51, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_19 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_51, %getitem_25), kwargs = {})
#   %add_52 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_24, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_52,), kwargs = {})
#   %mul_41 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_19, %rsqrt_12), kwargs = {})
#   %mul_42 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_41, %arg75_1), kwargs = {})
#   %add_53 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_42, %arg76_1), kwargs = {})
#   return %getitem_25,%buf134,%add_53
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1208832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 14)
    x1 = xindex // 14
    tmp0 = tl.load(in_ptr0 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 384*((x0 % 7)) + 2688*((x1 % 7)) + 18816*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 384.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 384*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/cy/ccylx2visb74vkmggwc6yo36jb2qet7c5vta35luq7q34hpqmjuh.py
# Topologically Sorted Source Nodes: [input_24, input_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_24 => add_tensor_27, view_118
#   input_25 => add_54, erf_4, mul_43, mul_44, mul_45
# Graph fragment:
#   %arg78_1 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=arg78_1]
#   %mm_default_27 : Tensor "f32[196, 1536][1536, 1]cuda:0" = PlaceHolder[target=mm_default_27]
#   %add_tensor_27 : Tensor "f32[196, 1536][1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg78_1, %mm_default_27), kwargs = {})
#   %view_118 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_27, [1, 14, 14, 1536]), kwargs = {})
#   %mul_43 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_118, 0.5), kwargs = {})
#   %mul_44 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_118, 0.7071067811865476), kwargs = {})
#   %erf_4 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_44,), kwargs = {})
#   %add_54 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_4, 1), kwargs = {})
#   %mul_45 : Tensor "f32[1, 14, 14, 1536][301056, 21504, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_43, %add_54), kwargs = {})
#   return %mul_45
triton_poi_fused__unsafe_view_addmm_gelu_38 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_38', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_38', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3618816}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_38(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/ae/caes2ryelihzuogdkakv4qee3kx4oka5n5uubpha2vhxaa52pod2.py
# Topologically Sorted Source Nodes: [x_55, x_60, x_62, permute_22, x_63, x_65, input_27, x_66, layer_norm_13], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_27 => add_tensor_26, view_120
#   layer_norm_13 => var_mean_13
#   permute_22 => permute_54
#   x_55 => view_99
#   x_60 => add_tensor_28, view_114
#   x_62 => view_115
#   x_63 => clone_37, view_116
#   x_65 => add_51
#   x_66 => add_55
# Graph fragment:
#   %mm_1 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %arg74_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg74_1]
#   %mm_default_28 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_28]
#   %arg80_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg80_1]
#   %mm_default_26 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_26]
#   %add_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_55]
#   %view_99 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [1, 14, 14, 384]), kwargs = {})
#   %add_tensor_28 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg74_1, %mm_default_28), kwargs = {})
#   %view_114 : Tensor "f32[4, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_28, [4, 49, 384]), kwargs = {})
#   %view_115 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_114, [1, 2, 2, 7, 7, 384]), kwargs = {})
#   %permute_54 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 2688, 18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_115, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_37 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_54,), kwargs = {memory_format: torch.contiguous_format})
#   %view_116 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_37, [1, 14, 14, 384]), kwargs = {})
#   %add_51 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_99, %view_116), kwargs = {})
#   %add_tensor_26 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg80_1, %mm_default_26), kwargs = {})
#   %view_120 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_26, [1, 14, 14, 384]), kwargs = {})
#   %add_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_51, %view_120), kwargs = {})
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_55, [3]), kwargs = {correction: 0, keepdim: True})
#   return %add_55,%getitem_27,%buf142
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 3136, 'r0_': 1508352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 14)
    x1 = xindex // 14
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_2 + 384*((x0 % 7)) + 2688*((x1 % 7)) + 18816*(x0 // 7) + 37632*(x1 // 7)), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_2 + 384*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr0 + (x3), tmp17, xmask)
    tl.store(out_ptr1 + (x3), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ep/cep7cz2cyizpubj5n6eelilhmk2gvrtbbyhkdjy4kwapflkm2i6j.py
# Topologically Sorted Source Nodes: [layer_norm_13, x_68, x_69, permute_24, x_70], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   layer_norm_13 => add_56, add_57, mul_46, mul_47, rsqrt_13, sub_20, var_mean_13
#   permute_24 => permute_58
#   x_68 => add_58, add_59, fmod_8, fmod_9, index_14, index_15, iota_8, iota_9
#   x_69 => view_122
#   x_70 => clone_39
# Graph fragment:
#   %add_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_55]
#   %getitem_27 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_27]
#   %buf142 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf142]
#   %arg81_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg81_1]
#   %arg82_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg82_1]
#   %var_mean_13 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_55, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_20 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_55, %getitem_27), kwargs = {})
#   %add_56 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_26, 1e-05), kwargs = {})
#   %rsqrt_13 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_56,), kwargs = {})
#   %mul_46 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_20, %rsqrt_13), kwargs = {})
#   %mul_47 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_46, %arg81_1), kwargs = {})
#   %add_57 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_47, %arg82_1), kwargs = {})
#   %iota_8 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_58 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_8, 3), kwargs = {})
#   %fmod_8 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_58, 14), kwargs = {})
#   %index_14 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%add_57, [None, %fmod_8]), kwargs = {})
#   %iota_9 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_59 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_9, 3), kwargs = {})
#   %fmod_9 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_59, 14), kwargs = {})
#   %index_15 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_14, [None, None, %fmod_9]), kwargs = {})
#   %view_122 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_15, [1, 2, 7, 2, 7, 384]), kwargs = {})
#   %permute_58 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 2688, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_122, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_39 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_58,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_39
triton_poi_fused_clone_native_layer_norm_permute_roll_view_40 = async_compile.triton('triton_poi_fused_clone_native_layer_norm_permute_roll_view_40', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_native_layer_norm_permute_roll_view_40', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 907808}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_native_layer_norm_permute_roll_view_40(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 384)
    x5 = ((xindex // 384) % 14)
    x6 = xindex // 5376
    x2 = ((xindex // 2688) % 2)
    x3 = ((xindex // 5376) % 7)
    x4 = xindex // 37632
    x7 = (xindex % 2688)
    tmp0 = tl.load(in_ptr0 + (x0 + 384*(((3 + x5) % 14)) + 5376*(((3 + x6) % 14))), xmask)
    tmp1 = tl.load(in_ptr1 + (14*(((3 + x6) % 14)) + (((3 + x5) % 14))), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (14*(((3 + x6) % 14)) + (((3 + x5) % 14))), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1], 384.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tl.store(out_ptr0 + (x7 + 2688*x3 + 18816*x2 + 37632*x4), tmp13, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ki/ckibzwjs4ghho733ptsp2jzlnohzmcjhf4kz3qrjekepiz5ef4aq.py
# Topologically Sorted Source Nodes: [attn_mask_10, setitem_18, setitem_19, setitem_20, setitem_21, setitem_22, setitem_23, setitem_24, setitem_25, setitem_26, attn_mask_12], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
# Source node to ATen node mapping:
#   attn_mask_10 => full_20
#   attn_mask_12 => clone_42, permute_63, view_132
#   setitem_18 => full_default_22
#   setitem_19 => full_default_23
#   setitem_20 => full_default_24
#   setitem_21 => full_default_25
#   setitem_22 => full_default_26
#   setitem_23 => full_default_27
#   setitem_24 => full_default_28
#   setitem_25 => full_default_29
#   setitem_26 => full_default_30
# Graph fragment:
#   %slice_scatter_default_43 : Tensor "f32[14, 14][14, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_43]
#   %slice_scatter_default_45 : Tensor "f32[14, 14][14, 1]cuda:0" = PlaceHolder[target=slice_scatter_default_45]
#   %full_20 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.full.default](args = ([14, 14], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_22 : Tensor "f32[7, 7][7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([7, 7], 0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_18 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%full_20, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_36 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_18, %full_default_22, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_37 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%full_20, %slice_scatter_default_36, 0, 0, -7), kwargs = {})
#   %full_default_23 : Tensor "f32[7, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([7, 4], 1), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_19 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_37, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_38 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_19, %full_default_23, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_39 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_37, %slice_scatter_default_38, 0, 0, -7), kwargs = {})
#   %full_default_24 : Tensor "f32[7, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([7, 3], 2), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_20 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_39, 0, 0, -7), kwargs = {})
#   %slice_scatter_default_40 : Tensor "f32[7, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_20, %full_default_24, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_41 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_39, %slice_scatter_default_40, 0, 0, -7), kwargs = {})
#   %full_default_25 : Tensor "f32[4, 7][7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 7], 3), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_21 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_41, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_42 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_21, %full_default_25, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_43 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_41, %slice_scatter_default_42, 0, -7, -3), kwargs = {})
#   %full_default_26 : Tensor "f32[4, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 4], 4), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_22 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_43, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_44 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_22, %full_default_26, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_45 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_43, %slice_scatter_default_44, 0, -7, -3), kwargs = {})
#   %full_default_27 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_23 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_45, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_46 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_23, %full_default_27, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_47 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_45, %slice_scatter_default_46, 0, -7, -3), kwargs = {})
#   %full_default_28 : Tensor "f32[3, 7][7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 7], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_24 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_47, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_48 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_24, %full_default_28, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_49 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_47, %slice_scatter_default_48, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_29 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_25 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_49, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_50 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_25, %full_default_29, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_51 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_49, %slice_scatter_default_50, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_30 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_26 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_51, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_52 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_26, %full_default_30, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_53 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_51, %slice_scatter_default_52, 0, -3, 9223372036854775807), kwargs = {})
#   %view_132 : Tensor "f32[2, 7, 2, 7][98, 14, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_53, [2, 7, 2, 7]), kwargs = {})
#   %permute_63 : Tensor "f32[2, 2, 7, 7][98, 7, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_132, [0, 2, 1, 3]), kwargs = {})
#   %clone_42 : Tensor "f32[2, 2, 7, 7][98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_63,), kwargs = {memory_format: torch.contiguous_format})
#   return %slice_scatter_default_43,%slice_scatter_default_45,%clone_42
triton_poi_fused_clone_fill_new_zeros_permute_view_41 = async_compile.triton('triton_poi_fused_clone_fill_new_zeros_permute_view_41', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 256}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_fill_new_zeros_permute_view_41', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_fill_new_zeros_permute_view_41(in_out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 14
    x0 = (xindex % 14)
    x2 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 7, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], 11, tl.int64)
    tmp5 = tmp1 < tmp4
    tmp6 = tmp3 & tmp5
    tmp7 = (x0).to(tl.int64)
    tmp8 = (tmp7).to(tl.int64)
    tmp9 = tl.full([1], 7, tl.int64)
    tmp10 = tmp8 < tmp9
    tmp11 = tmp10 & tmp6
    tmp12 = tl.full([1], 3.0, tl.float32)
    tmp13 = tl.full(tmp12.shape, 0.0, tmp12.dtype)
    tmp14 = tl.where(tmp11, tmp12, tmp13)
    tmp15 = (x1).to(tl.int64)
    tmp16 = (tmp15).to(tl.int64)
    tmp17 = tmp16 < tmp9
    tmp18 = tmp17 & tmp6
    tmp19 = (x0).to(tl.int64)
    tmp20 = (tmp19).to(tl.int64)
    tmp21 = tl.full([1], 11, tl.int64)
    tmp22 = tmp20 >= tmp21
    tmp23 = tmp22 & tmp18
    tmp24 = tl.full([1], 2.0, tl.float32)
    tmp25 = tl.full(tmp24.shape, 0.0, tmp24.dtype)
    tmp26 = tl.where(tmp23, tmp24, tmp25)
    tmp27 = (x1).to(tl.int64)
    tmp28 = (tmp27).to(tl.int64)
    tmp29 = tl.full([1], 7, tl.int64)
    tmp30 = tmp28 < tmp29
    tmp31 = tmp30 & tmp18
    tmp32 = (x0).to(tl.int64)
    tmp33 = (tmp32).to(tl.int64)
    tmp34 = tl.full([1], 7, tl.int64)
    tmp35 = tmp33 >= tmp34
    tmp36 = tl.full([1], 11, tl.int64)
    tmp37 = tmp33 < tmp36
    tmp38 = tmp35 & tmp37
    tmp39 = tmp38 & tmp31
    tmp40 = tl.full([1], 1.0, tl.float32)
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp39, tmp40, tmp41)
    tmp43 = (x1).to(tl.int64)
    tmp44 = (tmp43).to(tl.int64)
    tmp45 = tmp44 < tmp34
    tmp46 = tmp45 & tmp31
    tmp47 = (x0).to(tl.int64)
    tmp48 = (tmp47).to(tl.int64)
    tmp49 = tl.full([1], 7, tl.int64)
    tmp50 = tmp48 < tmp49
    tmp51 = tmp50 & tmp46
    tmp52 = tl.full([1], 0.0, tl.float32)
    tmp53 = tl.full(tmp52.shape, 0.0, tmp52.dtype)
    tmp54 = tl.where(tmp51, tmp52, tmp53)
    tmp55 = tl.full([1], 0.0, tl.float32)
    tmp56 = tl.where(tmp50, tmp54, tmp55)
    tmp57 = tl.full(tmp56.shape, 0.0, tmp56.dtype)
    tmp58 = tl.where(tmp46, tmp56, tmp57)
    tmp59 = tl.full([1], 0.0, tl.float32)
    tmp60 = tl.where(tmp45, tmp58, tmp59)
    tmp61 = tl.where(tmp38, tmp42, tmp60)
    tmp62 = tl.full(tmp61.shape, 0.0, tmp61.dtype)
    tmp63 = tl.where(tmp31, tmp61, tmp62)
    tmp64 = tmp33 < tmp34
    tmp65 = tmp64 & tmp31
    tmp66 = tl.full([1], 0.0, tl.float32)
    tmp67 = tl.full(tmp66.shape, 0.0, tmp66.dtype)
    tmp68 = tl.where(tmp65, tmp66, tmp67)
    tmp69 = tl.where(tmp64, tmp68, tmp59)
    tmp70 = tl.full(tmp69.shape, 0.0, tmp69.dtype)
    tmp71 = tl.where(tmp31, tmp69, tmp70)
    tmp72 = tl.full([1], 0.0, tl.float32)
    tmp73 = tl.where(tmp30, tmp71, tmp72)
    tmp74 = tl.where(tmp30, tmp63, tmp73)
    tmp75 = tl.where(tmp22, tmp26, tmp74)
    tmp76 = tl.full(tmp75.shape, 0.0, tmp75.dtype)
    tmp77 = tl.where(tmp18, tmp75, tmp76)
    tmp78 = tmp20 >= tmp29
    tmp79 = tmp20 < tmp21
    tmp80 = tmp78 & tmp79
    tmp81 = tmp80 & tmp18
    tmp82 = tl.full([1], 1.0, tl.float32)
    tmp83 = tl.full(tmp82.shape, 0.0, tmp82.dtype)
    tmp84 = tl.where(tmp81, tmp82, tmp83)
    tmp85 = tl.where(tmp80, tmp84, tmp73)
    tmp86 = tl.full(tmp85.shape, 0.0, tmp85.dtype)
    tmp87 = tl.where(tmp18, tmp85, tmp86)
    tmp88 = tmp20 < tmp29
    tmp89 = tmp88 & tmp18
    tmp90 = tl.full([1], 0.0, tl.float32)
    tmp91 = tl.full(tmp90.shape, 0.0, tmp90.dtype)
    tmp92 = tl.where(tmp89, tmp90, tmp91)
    tmp93 = tl.where(tmp88, tmp92, tmp72)
    tmp94 = tl.full(tmp93.shape, 0.0, tmp93.dtype)
    tmp95 = tl.where(tmp18, tmp93, tmp94)
    tmp96 = tl.full([1], 0.0, tl.float32)
    tmp97 = tl.where(tmp17, tmp95, tmp96)
    tmp98 = tl.where(tmp17, tmp87, tmp97)
    tmp99 = tl.where(tmp17, tmp77, tmp98)
    tmp100 = tl.where(tmp10, tmp14, tmp99)
    tmp101 = tl.full(tmp100.shape, 0.0, tmp100.dtype)
    tmp102 = tl.where(tmp6, tmp100, tmp101)
    tmp103 = tmp1 < tmp2
    tmp104 = (x0).to(tl.int64)
    tmp105 = (tmp104).to(tl.int64)
    tmp106 = tl.full([1], 11, tl.int64)
    tmp107 = tmp105 >= tmp106
    tmp108 = tmp107 & tmp103
    tmp109 = tl.full([1], 2.0, tl.float32)
    tmp110 = tl.full(tmp109.shape, 0.0, tmp109.dtype)
    tmp111 = tl.where(tmp108, tmp109, tmp110)
    tmp112 = (x1).to(tl.int64)
    tmp113 = (tmp112).to(tl.int64)
    tmp114 = tl.full([1], 7, tl.int64)
    tmp115 = tmp113 < tmp114
    tmp116 = tmp115 & tmp103
    tmp117 = (x0).to(tl.int64)
    tmp118 = (tmp117).to(tl.int64)
    tmp119 = tl.full([1], 7, tl.int64)
    tmp120 = tmp118 >= tmp119
    tmp121 = tl.full([1], 11, tl.int64)
    tmp122 = tmp118 < tmp121
    tmp123 = tmp120 & tmp122
    tmp124 = tmp123 & tmp116
    tmp125 = tl.full([1], 1.0, tl.float32)
    tmp126 = tl.full(tmp125.shape, 0.0, tmp125.dtype)
    tmp127 = tl.where(tmp124, tmp125, tmp126)
    tmp128 = (x1).to(tl.int64)
    tmp129 = (tmp128).to(tl.int64)
    tmp130 = tmp129 < tmp119
    tmp131 = tmp130 & tmp116
    tmp132 = (x0).to(tl.int64)
    tmp133 = (tmp132).to(tl.int64)
    tmp134 = tl.full([1], 7, tl.int64)
    tmp135 = tmp133 < tmp134
    tmp136 = tmp135 & tmp131
    tmp137 = tl.full([1], 0.0, tl.float32)
    tmp138 = tl.full(tmp137.shape, 0.0, tmp137.dtype)
    tmp139 = tl.where(tmp136, tmp137, tmp138)
    tmp140 = tl.full([1], 0.0, tl.float32)
    tmp141 = tl.where(tmp135, tmp139, tmp140)
    tmp142 = tl.full(tmp141.shape, 0.0, tmp141.dtype)
    tmp143 = tl.where(tmp131, tmp141, tmp142)
    tmp144 = tl.full([1], 0.0, tl.float32)
    tmp145 = tl.where(tmp130, tmp143, tmp144)
    tmp146 = tl.where(tmp123, tmp127, tmp145)
    tmp147 = tl.full(tmp146.shape, 0.0, tmp146.dtype)
    tmp148 = tl.where(tmp116, tmp146, tmp147)
    tmp149 = tmp118 < tmp119
    tmp150 = tmp149 & tmp116
    tmp151 = tl.full([1], 0.0, tl.float32)
    tmp152 = tl.full(tmp151.shape, 0.0, tmp151.dtype)
    tmp153 = tl.where(tmp150, tmp151, tmp152)
    tmp154 = tl.where(tmp149, tmp153, tmp144)
    tmp155 = tl.full(tmp154.shape, 0.0, tmp154.dtype)
    tmp156 = tl.where(tmp116, tmp154, tmp155)
    tmp157 = tl.full([1], 0.0, tl.float32)
    tmp158 = tl.where(tmp115, tmp156, tmp157)
    tmp159 = tl.where(tmp115, tmp148, tmp158)
    tmp160 = tl.where(tmp107, tmp111, tmp159)
    tmp161 = tl.full(tmp160.shape, 0.0, tmp160.dtype)
    tmp162 = tl.where(tmp103, tmp160, tmp161)
    tmp163 = tmp105 >= tmp114
    tmp164 = tmp105 < tmp106
    tmp165 = tmp163 & tmp164
    tmp166 = tmp165 & tmp103
    tmp167 = tl.full([1], 1.0, tl.float32)
    tmp168 = tl.full(tmp167.shape, 0.0, tmp167.dtype)
    tmp169 = tl.where(tmp166, tmp167, tmp168)
    tmp170 = tl.where(tmp165, tmp169, tmp158)
    tmp171 = tl.full(tmp170.shape, 0.0, tmp170.dtype)
    tmp172 = tl.where(tmp103, tmp170, tmp171)
    tmp173 = tmp105 < tmp114
    tmp174 = tmp173 & tmp103
    tmp175 = tl.full([1], 0.0, tl.float32)
    tmp176 = tl.full(tmp175.shape, 0.0, tmp175.dtype)
    tmp177 = tl.where(tmp174, tmp175, tmp176)
    tmp178 = tl.where(tmp173, tmp177, tmp157)
    tmp179 = tl.full(tmp178.shape, 0.0, tmp178.dtype)
    tmp180 = tl.where(tmp103, tmp178, tmp179)
    tmp181 = tl.full([1], 0.0, tl.float32)
    tmp182 = tl.where(tmp103, tmp180, tmp181)
    tmp183 = tl.where(tmp103, tmp172, tmp182)
    tmp184 = tl.where(tmp103, tmp162, tmp183)
    tmp185 = tl.where(tmp6, tmp102, tmp184)
    tmp186 = tmp8 >= tmp9
    tmp187 = tl.full([1], 11, tl.int64)
    tmp188 = tmp8 < tmp187
    tmp189 = tmp186 & tmp188
    tmp190 = tmp189 & tmp6
    tmp191 = tl.full([1], 4.0, tl.float32)
    tmp192 = tl.full(tmp191.shape, 0.0, tmp191.dtype)
    tmp193 = tl.where(tmp190, tmp191, tmp192)
    tmp194 = tl.where(tmp189, tmp193, tmp185)
    tmp195 = tl.full(tmp194.shape, 0.0, tmp194.dtype)
    tmp196 = tl.where(tmp6, tmp194, tmp195)
    tmp197 = tl.where(tmp6, tmp196, tmp185)
    tmp198 = tmp1 >= tmp4
    tmp199 = (x0).to(tl.int64)
    tmp200 = (tmp199).to(tl.int64)
    tmp201 = tl.full([1], 11, tl.int64)
    tmp202 = tmp200 >= tmp201
    tmp203 = tmp202 & tmp198
    tmp204 = tl.full([1], 8.0, tl.float32)
    tmp205 = tl.full(tmp204.shape, 0.0, tmp204.dtype)
    tmp206 = tl.where(tmp203, tmp204, tmp205)
    tmp207 = (x1).to(tl.int64)
    tmp208 = (tmp207).to(tl.int64)
    tmp209 = tmp208 >= tmp201
    tmp210 = tmp209 & tmp198
    tmp211 = (x0).to(tl.int64)
    tmp212 = (tmp211).to(tl.int64)
    tmp213 = tl.full([1], 7, tl.int64)
    tmp214 = tmp212 >= tmp213
    tmp215 = tl.full([1], 11, tl.int64)
    tmp216 = tmp212 < tmp215
    tmp217 = tmp214 & tmp216
    tmp218 = tmp217 & tmp210
    tmp219 = tl.full([1], 7.0, tl.float32)
    tmp220 = tl.full(tmp219.shape, 0.0, tmp219.dtype)
    tmp221 = tl.where(tmp218, tmp219, tmp220)
    tmp222 = (x1).to(tl.int64)
    tmp223 = (tmp222).to(tl.int64)
    tmp224 = tmp223 >= tmp215
    tmp225 = tmp224 & tmp210
    tmp226 = (x0).to(tl.int64)
    tmp227 = (tmp226).to(tl.int64)
    tmp228 = tl.full([1], 7, tl.int64)
    tmp229 = tmp227 < tmp228
    tmp230 = tmp229 & tmp225
    tmp231 = tl.full([1], 6.0, tl.float32)
    tmp232 = tl.full(tmp231.shape, 0.0, tmp231.dtype)
    tmp233 = tl.where(tmp230, tmp231, tmp232)
    tmp234 = (x1).to(tl.int64)
    tmp235 = (tmp234).to(tl.int64)
    tmp236 = tmp235 >= tmp228
    tmp237 = tl.full([1], 11, tl.int64)
    tmp238 = tmp235 < tmp237
    tmp239 = tmp236 & tmp238
    tmp240 = tmp239 & tmp225
    tmp241 = (x0).to(tl.int64)
    tmp242 = (tmp241).to(tl.int64)
    tmp243 = tl.full([1], 11, tl.int64)
    tmp244 = tmp242 >= tmp243
    tmp245 = tmp244 & tmp240
    tmp246 = tl.full([1], 5.0, tl.float32)
    tmp247 = tl.full(tmp246.shape, 0.0, tmp246.dtype)
    tmp248 = tl.where(tmp245, tmp246, tmp247)
    tmp249 = tl.where(tmp244, tmp248, tmp197)
    tmp250 = tl.full(tmp249.shape, 0.0, tmp249.dtype)
    tmp251 = tl.where(tmp240, tmp249, tmp250)
    tmp252 = tl.where(tmp239, tmp251, tmp197)
    tmp253 = tl.where(tmp229, tmp233, tmp252)
    tmp254 = tl.full(tmp253.shape, 0.0, tmp253.dtype)
    tmp255 = tl.where(tmp225, tmp253, tmp254)
    tmp256 = tmp223 >= tmp213
    tmp257 = tmp223 < tmp215
    tmp258 = tmp256 & tmp257
    tmp259 = tmp258 & tmp210
    tmp260 = (x0).to(tl.int64)
    tmp261 = (tmp260).to(tl.int64)
    tmp262 = tl.full([1], 11, tl.int64)
    tmp263 = tmp261 >= tmp262
    tmp264 = tmp263 & tmp259
    tmp265 = tl.full([1], 5.0, tl.float32)
    tmp266 = tl.full(tmp265.shape, 0.0, tmp265.dtype)
    tmp267 = tl.where(tmp264, tmp265, tmp266)
    tmp268 = tl.where(tmp263, tmp267, tmp197)
    tmp269 = tl.full(tmp268.shape, 0.0, tmp268.dtype)
    tmp270 = tl.where(tmp259, tmp268, tmp269)
    tmp271 = tl.where(tmp258, tmp270, tmp197)
    tmp272 = tl.where(tmp224, tmp255, tmp271)
    tmp273 = tl.where(tmp217, tmp221, tmp272)
    tmp274 = tl.full(tmp273.shape, 0.0, tmp273.dtype)
    tmp275 = tl.where(tmp210, tmp273, tmp274)
    tmp276 = tmp212 < tmp213
    tmp277 = tmp276 & tmp210
    tmp278 = tl.full([1], 6.0, tl.float32)
    tmp279 = tl.full(tmp278.shape, 0.0, tmp278.dtype)
    tmp280 = tl.where(tmp277, tmp278, tmp279)
    tmp281 = tl.where(tmp276, tmp280, tmp271)
    tmp282 = tl.full(tmp281.shape, 0.0, tmp281.dtype)
    tmp283 = tl.where(tmp210, tmp281, tmp282)
    tmp284 = tl.full([1], 7, tl.int64)
    tmp285 = tmp208 >= tmp284
    tmp286 = tmp208 < tmp201
    tmp287 = tmp285 & tmp286
    tmp288 = tmp287 & tmp198
    tmp289 = (x0).to(tl.int64)
    tmp290 = (tmp289).to(tl.int64)
    tmp291 = tl.full([1], 11, tl.int64)
    tmp292 = tmp290 >= tmp291
    tmp293 = tmp292 & tmp288
    tmp294 = tl.full([1], 5.0, tl.float32)
    tmp295 = tl.full(tmp294.shape, 0.0, tmp294.dtype)
    tmp296 = tl.where(tmp293, tmp294, tmp295)
    tmp297 = tl.where(tmp292, tmp296, tmp197)
    tmp298 = tl.full(tmp297.shape, 0.0, tmp297.dtype)
    tmp299 = tl.where(tmp288, tmp297, tmp298)
    tmp300 = tl.where(tmp287, tmp299, tmp197)
    tmp301 = tl.where(tmp209, tmp283, tmp300)
    tmp302 = tl.where(tmp209, tmp275, tmp301)
    tmp303 = tl.where(tmp202, tmp206, tmp302)
    tmp304 = tl.full(tmp303.shape, 0.0, tmp303.dtype)
    tmp305 = tl.where(tmp198, tmp303, tmp304)
    tmp306 = tmp200 >= tmp284
    tmp307 = tmp200 < tmp201
    tmp308 = tmp306 & tmp307
    tmp309 = tmp308 & tmp198
    tmp310 = tl.full([1], 7.0, tl.float32)
    tmp311 = tl.full(tmp310.shape, 0.0, tmp310.dtype)
    tmp312 = tl.where(tmp309, tmp310, tmp311)
    tmp313 = tl.where(tmp308, tmp312, tmp301)
    tmp314 = tl.full(tmp313.shape, 0.0, tmp313.dtype)
    tmp315 = tl.where(tmp198, tmp313, tmp314)
    tmp316 = tmp200 < tmp284
    tmp317 = tmp316 & tmp198
    tmp318 = tl.full([1], 6.0, tl.float32)
    tmp319 = tl.full(tmp318.shape, 0.0, tmp318.dtype)
    tmp320 = tl.where(tmp317, tmp318, tmp319)
    tmp321 = tl.where(tmp316, tmp320, tmp300)
    tmp322 = tl.full(tmp321.shape, 0.0, tmp321.dtype)
    tmp323 = tl.where(tmp198, tmp321, tmp322)
    tmp324 = tmp8 >= tmp187
    tmp325 = tmp324 & tmp6
    tmp326 = tl.full([1], 5.0, tl.float32)
    tmp327 = tl.full(tmp326.shape, 0.0, tmp326.dtype)
    tmp328 = tl.where(tmp325, tmp326, tmp327)
    tmp329 = tl.where(tmp324, tmp328, tmp197)
    tmp330 = tl.full(tmp329.shape, 0.0, tmp329.dtype)
    tmp331 = tl.where(tmp6, tmp329, tmp330)
    tmp332 = tl.where(tmp6, tmp331, tmp197)
    tmp333 = tl.where(tmp198, tmp323, tmp332)
    tmp334 = tl.where(tmp198, tmp315, tmp333)
    tmp335 = tl.where(tmp198, tmp305, tmp334)
    tl.store(in_out_ptr0 + (x2), tmp335, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nc/cnc2u457mubjotlapsria5yipl5rdzc32ievbmfk4ej3o64ipfo3.py
# Topologically Sorted Source Nodes: [attn_26, relative_position_bias_15, relative_position_bias_16, permute_23, contiguous_10, relative_position_bias_17, attn_27, attn_28, setitem_23, setitem_24, setitem_25, setitem_26, attn_mask_12, unsqueeze_14, unsqueeze_15, attn_mask_13, eq_2, attn_mask_14, ne_2, masked_fill_4, unsqueeze_16, unsqueeze_17, attn_29, attn_30, attn_31], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_26 => view_129
#   attn_27 => add_60
#   attn_28 => view_134
#   attn_29 => add_61
#   attn_30 => view_135
#   attn_31 => div_5, exp_default_6, sub_tensor_6
#   attn_mask_12 => clone_42, permute_63, view_132, view_133
#   attn_mask_13 => sub_21
#   attn_mask_14 => full_default_32, where_5
#   contiguous_10 => clone_38
#   eq_2 => eq_2
#   masked_fill_4 => full_default_31, where_4
#   ne_2 => ne_2
#   permute_23 => permute_57
#   relative_position_bias_15 => index_13
#   relative_position_bias_16 => view_121
#   relative_position_bias_17 => unsqueeze_13
#   setitem_23 => full_default_27
#   setitem_24 => full_default_28
#   setitem_25 => full_default_29
#   setitem_26 => full_default_30
#   unsqueeze_14 => unsqueeze_14
#   unsqueeze_15 => unsqueeze_15
#   unsqueeze_16 => unsqueeze_16
#   unsqueeze_17 => unsqueeze_17
# Graph fragment:
#   %bmm_10 : Tensor "f32[48, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_10]
#   %arg84_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg84_1]
#   %arg83_1 : Tensor "f32[169, 12][12, 1]cuda:0" = PlaceHolder[target=arg83_1]
#   %clone_42 : Tensor "f32[2, 2, 7, 7][98, 7, 14, 1]cuda:0" = PlaceHolder[target=clone_42]
#   %add_61 : Tensor "f32[1, 4, 12, 49, 49][116736, 29184, 2432, 49, 1]cuda:0" = PlaceHolder[target=add_61]
#   %getitem_70 : Tensor "f32[4, 12, 49, 1][588, 49, 1, 2368]cuda:0" = PlaceHolder[target=getitem_70]
#   %getitem_71 : Tensor "f32[4, 12, 49, 1][588, 49, 1, 2368]cuda:0" = PlaceHolder[target=getitem_71]
#   %view_129 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_10, [4, 12, 49, 49]), kwargs = {})
#   %index_13 : Tensor "f32[2401, 12][12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg83_1, [%arg84_1]), kwargs = {})
#   %view_121 : Tensor "f32[49, 49, 12][588, 12, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_13, [49, 49, -1]), kwargs = {})
#   %permute_57 : Tensor "f32[12, 49, 49][1, 588, 12]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_121, [2, 0, 1]), kwargs = {})
#   %clone_38 : Tensor "f32[12, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_57,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_13 : Tensor "f32[1, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_38, 0), kwargs = {})
#   %add_60 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_129, %unsqueeze_13), kwargs = {})
#   %view_134 : Tensor "f32[1, 4, 12, 49, 49][115248, 28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_60, [1, 4, 12, 49, 49]), kwargs = {})
#   %full_default_27 : Tensor "f32[4, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([4, 3], 5), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_23 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_45, 0, -7, -3), kwargs = {})
#   %slice_scatter_default_46 : Tensor "f32[4, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_23, %full_default_27, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_47 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_45, %slice_scatter_default_46, 0, -7, -3), kwargs = {})
#   %full_default_28 : Tensor "f32[3, 7][7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 7], 6), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_24 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_47, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_48 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_24, %full_default_28, 1, 0, -7), kwargs = {})
#   %slice_scatter_default_49 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_47, %slice_scatter_default_48, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_29 : Tensor "f32[3, 4][4, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 4], 7), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_25 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_49, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_50 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_25, %full_default_29, 1, -7, -3), kwargs = {})
#   %slice_scatter_default_51 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_49, %slice_scatter_default_50, 0, -3, 9223372036854775807), kwargs = {})
#   %full_default_30 : Tensor "f32[3, 3][3, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([3, 3], 8), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %slice_tensor_26 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_scatter_default_51, 0, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_52 : Tensor "f32[3, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_tensor_26, %full_default_30, 1, -3, 9223372036854775807), kwargs = {})
#   %slice_scatter_default_53 : Tensor "f32[14, 14][14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice_scatter.default](args = (%slice_scatter_default_51, %slice_scatter_default_52, 0, -3, 9223372036854775807), kwargs = {})
#   %view_132 : Tensor "f32[2, 7, 2, 7][98, 14, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_scatter_default_53, [2, 7, 2, 7]), kwargs = {})
#   %permute_63 : Tensor "f32[2, 2, 7, 7][98, 7, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_132, [0, 2, 1, 3]), kwargs = {})
#   %clone_42 : Tensor "f32[2, 2, 7, 7][98, 49, 7, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_63,), kwargs = {memory_format: torch.contiguous_format})
#   %view_133 : Tensor "f32[4, 49][49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_42, [4, 49]), kwargs = {})
#   %unsqueeze_14 : Tensor "f32[4, 1, 49][49, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_133, 1), kwargs = {})
#   %unsqueeze_15 : Tensor "f32[4, 49, 1][49, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%view_133, 2), kwargs = {})
#   %sub_21 : Tensor "f32[4, 49, 49][2401, 49, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.sub.Tensor](args = (%unsqueeze_14, %unsqueeze_15), kwargs = {})
#   %eq_2 : Tensor "b8[4, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Scalar](args = (%sub_21, 0), kwargs = {})
#   %full_default_32 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %ne_2 : Tensor "b8[4, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%sub_21, 0), kwargs = {})
#   %full_default_31 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -100.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where_4 : Tensor "f32[4, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%ne_2, %full_default_31, %sub_21), kwargs = {})
#   %where_5 : Tensor "f32[4, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%eq_2, %full_default_32, %where_4), kwargs = {})
#   %unsqueeze_16 : Tensor "f32[4, 1, 49, 49][2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%where_5, 1), kwargs = {})
#   %unsqueeze_17 : Tensor "f32[1, 4, 1, 49, 49][9604, 2401, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_16, 0), kwargs = {})
#   %add_61 : Tensor "f32[1, 4, 12, 49, 49][115248, 28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_134, %unsqueeze_17), kwargs = {})
#   %view_135 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_61, [-1, 12, 49, 49]), kwargs = {})
#   %prepare_softmax_online_default_6 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%view_135, -1), kwargs = {})
#   %sub_tensor_6 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_135, %getitem_70), kwargs = {})
#   %exp_default_6 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_6,), kwargs = {})
#   %div_5 : Tensor "f32[4, 12, 49, 49][28812, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_6, %getitem_71), kwargs = {})
#   return %add_61,%getitem_70,%getitem_71,%expand_22
triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42 = async_compile.triton('triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 4096, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 784, 'r0_': 1402968}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2352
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
    r0_3 = r0_index
    x5 = xindex
    x0 = (xindex % 49)
    x1 = ((xindex // 49) % 12)
    x2 = xindex // 588
    x4 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_3 + 49*x5), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_3 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp9 = tl.load(in_ptr3 + (7*((x2 % 2)) + 14*(r0_3 // 7) + 98*(x2 // 2) + ((r0_3 % 7))), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (7*((x2 % 2)) + 14*(x0 // 7) + 98*(x2 // 2) + ((x0 % 7))), xmask, eviction_policy='evict_last')
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 12*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp11 = tmp9 - tmp10
    tmp12 = tl.full([1, 1], 0.0, tl.float32)
    tmp13 = tmp11 == tmp12
    tmp14 = tmp11 != tmp12
    tmp15 = tl.full([1, 1], -100.0, tl.float32)
    tmp16 = tl.where(tmp14, tmp15, tmp11)
    tmp17 = tl.where(tmp13, tmp12, tmp16)
    tmp18 = tmp8 + tmp17
    tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
    tmp21 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp23 = tl.where(r0_mask & xmask, tmp21, float("-inf"))
    tmp24 = triton_helpers.fmax2(tmp23, 1)[:, None].to(tl.float32)
    tmp25 = tmp19 - tmp24
    tmp26 = libdevice.exp(tmp25)
    tmp27 = tl.broadcast_to(tmp26, [XBLOCK, R0_BLOCK])
    tmp29 = tl.where(r0_mask & xmask, tmp27, 0)
    tmp30 = tl.sum(tmp29, 1)[:, None].to(tl.float32)
    tmp31 = tmp18 - tmp24
    tmp32 = libdevice.exp(tmp31)
    tmp33 = (tmp32 / tmp30)
    tl.store(in_out_ptr0 + (r0_3 + 49*x0 + 2432*x4), tmp33, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/zu/czup5dq4k32gsselgzbfdr62hkr5jgt4nxuvz4qffkt5oloflnic.py
# Topologically Sorted Source Nodes: [x_72, x_74, permute_27, x_75, x_76, x_78, layer_norm_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_14 => add_65, add_66, mul_49, mul_50, rsqrt_14, sub_23, var_mean_14
#   permute_27 => permute_66
#   x_72 => add_tensor_24, view_141
#   x_74 => view_142
#   x_75 => clone_45, view_143
#   x_76 => add_62, add_63, fmod_10, fmod_11, index_16, index_17, iota_10, iota_11
#   x_78 => add_64
# Graph fragment:
#   %add_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_55]
#   %arg88_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %mm_default_24 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_24]
#   %getitem_29 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_29]
#   %buf161 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf161]
#   %arg89_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg89_1]
#   %arg90_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg90_1]
#   %add_tensor_24 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg88_1, %mm_default_24), kwargs = {})
#   %view_141 : Tensor "f32[4, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [4, 49, 384]), kwargs = {})
#   %view_142 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_141, [1, 2, 2, 7, 7, 384]), kwargs = {})
#   %permute_66 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 2688, 18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_142, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_45 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_66,), kwargs = {memory_format: torch.contiguous_format})
#   %view_143 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_45, [1, 14, 14, 384]), kwargs = {})
#   %iota_10 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_62 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 11), kwargs = {})
#   %fmod_10 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_62, 14), kwargs = {})
#   %index_16 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_143, [None, %fmod_10]), kwargs = {})
#   %iota_11 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_63 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 11), kwargs = {})
#   %fmod_11 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_63, 14), kwargs = {})
#   %index_17 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_16, [None, None, %fmod_11]), kwargs = {})
#   %add_64 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %index_17), kwargs = {})
#   %var_mean_14 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_64, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_23 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_64, %getitem_29), kwargs = {})
#   %add_65 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_28, 1e-05), kwargs = {})
#   %rsqrt_14 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_65,), kwargs = {})
#   %mul_49 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_23, %rsqrt_14), kwargs = {})
#   %mul_50 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_49, %arg89_1), kwargs = {})
#   %add_66 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_50, %arg90_1), kwargs = {})
#   return %getitem_29,%buf161,%add_66
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1208832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 14)
    x1 = xindex // 14
    tmp0 = tl.load(in_ptr0 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_2 + 384*(((11 + x0) % 7)) + 2688*(((11 + x1) % 7)) + 18816*((((11 + x0) // 7) % 2)) + 37632*((((11 + x1) // 7) % 2))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 384.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_2 + 384*x3), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/sn/csnunjjmwkcmltv7qu67ko3ufh5gvheyln2rj2p6rj6g5yuakkvr.py
# Topologically Sorted Source Nodes: [x_72, x_74, permute_27, x_75, x_76, x_78, input_32, x_79, layer_norm_15, x_81, permute_29, x_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_32 => add_tensor_22, view_147
#   layer_norm_15 => add_69, add_70, mul_54, mul_55, rsqrt_15, sub_24, var_mean_15
#   permute_27 => permute_66
#   permute_29 => permute_70
#   x_72 => add_tensor_24, view_141
#   x_74 => view_142
#   x_75 => clone_45, view_143
#   x_76 => add_62, add_63, fmod_10, fmod_11, index_16, index_17, iota_10, iota_11
#   x_78 => add_64
#   x_79 => add_68
#   x_81 => view_149
#   x_82 => clone_47
# Graph fragment:
#   %add_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_55]
#   %arg88_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg88_1]
#   %mm_default_24 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_24]
#   %arg94_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg94_1]
#   %mm_default_22 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_22]
#   %add_68 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_68]
#   %getitem_31 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=getitem_31]
#   %buf169 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 196]cuda:0" = PlaceHolder[target=buf169]
#   %arg95_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg95_1]
#   %arg96_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg96_1]
#   %add_tensor_24 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg88_1, %mm_default_24), kwargs = {})
#   %view_141 : Tensor "f32[4, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_24, [4, 49, 384]), kwargs = {})
#   %view_142 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_141, [1, 2, 2, 7, 7, 384]), kwargs = {})
#   %permute_66 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 2688, 18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_142, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_45 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_66,), kwargs = {memory_format: torch.contiguous_format})
#   %view_143 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_45, [1, 14, 14, 384]), kwargs = {})
#   %iota_10 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_62 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_10, 11), kwargs = {})
#   %fmod_10 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_62, 14), kwargs = {})
#   %index_16 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_143, [None, %fmod_10]), kwargs = {})
#   %iota_11 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_63 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_11, 11), kwargs = {})
#   %fmod_11 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_63, 14), kwargs = {})
#   %index_17 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_16, [None, None, %fmod_11]), kwargs = {})
#   %add_64 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_55, %index_17), kwargs = {})
#   %add_tensor_22 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg94_1, %mm_default_22), kwargs = {})
#   %view_147 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_22, [1, 14, 14, 384]), kwargs = {})
#   %add_68 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_64, %view_147), kwargs = {})
#   %var_mean_15 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_68, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_68, %getitem_31), kwargs = {})
#   %add_69 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_30, 1e-05), kwargs = {})
#   %rsqrt_15 : Tensor "f32[1, 14, 14, 1][196, 14, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_69,), kwargs = {})
#   %mul_54 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_15), kwargs = {})
#   %mul_55 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_54, %arg95_1), kwargs = {})
#   %add_70 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_55, %arg96_1), kwargs = {})
#   %view_149 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_70, [1, 2, 7, 2, 7, 384]), kwargs = {})
#   %permute_70 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 2688, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_149, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_47 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_70,), kwargs = {memory_format: torch.contiguous_format})
#   return %add_68,%getitem_31,%buf169,%clone_47
triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2715648}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_2 = r0_index
    x3 = xindex
    x0 = (xindex % 14)
    x1 = xindex // 14
    x4 = (xindex % 7)
    x5 = ((xindex // 7) % 2)
    x6 = ((xindex // 14) % 7)
    x7 = xindex // 98
    tmp0 = tl.load(in_out_ptr0 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr1 + (r0_2 + 384*(((11 + x0) % 7)) + 2688*(((11 + x1) % 7)) + 18816*((((11 + x0) // 7) % 2)) + 37632*((((11 + x1) // 7) % 2))), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_2 + 384*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 384, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 384.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_2 + 384*x3), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_2 + 384*x4 + 2688*x6 + 18816*x5 + 37632*x7), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/4p/c4ppqghcotjhykfbhy2eqacxtjb7p2dizpooaoatt3bvmebwmgcr.py
# Topologically Sorted Source Nodes: [x_120, x_122, permute_45, x_123, x_124, x_126, input_52, x_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
# Source node to ATen node mapping:
#   input_52 => add_tensor_6, view_243
#   permute_45 => permute_110
#   x_120 => add_tensor_8, view_237
#   x_122 => view_238
#   x_123 => clone_75, view_239
#   x_124 => add_104, add_105, fmod_18, fmod_19, index_28, index_29, iota_18, iota_19
#   x_126 => add_106
#   x_127 => add_110
# Graph fragment:
#   %add_97 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_97]
#   %arg144_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg144_1]
#   %mm_default_8 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_8]
#   %arg150_1 : Tensor "f32[384][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %mm_default_6 : Tensor "f32[196, 384][384, 1]cuda:0" = PlaceHolder[target=mm_default_6]
#   %add_tensor_8 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg144_1, %mm_default_8), kwargs = {})
#   %view_237 : Tensor "f32[4, 49, 384][18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_8, [4, 49, 384]), kwargs = {})
#   %view_238 : Tensor "f32[1, 2, 2, 7, 7, 384][75264, 37632, 18816, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_237, [1, 2, 2, 7, 7, 384]), kwargs = {})
#   %permute_110 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 2688, 18816, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_238, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %clone_75 : Tensor "f32[1, 2, 7, 2, 7, 384][75264, 37632, 5376, 2688, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_110,), kwargs = {memory_format: torch.contiguous_format})
#   %view_239 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%clone_75, [1, 14, 14, 384]), kwargs = {})
#   %iota_18 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_104 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_18, 11), kwargs = {})
#   %fmod_18 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_104, 14), kwargs = {})
#   %index_28 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%view_239, [None, %fmod_18]), kwargs = {})
#   %iota_19 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (14,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %add_105 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%iota_19, 11), kwargs = {})
#   %fmod_19 : Tensor "i64[14][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.fmod.Scalar](args = (%add_105, 14), kwargs = {})
#   %index_29 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%index_28, [None, None, %fmod_19]), kwargs = {})
#   %add_106 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_97, %index_29), kwargs = {})
#   %add_tensor_6 : Tensor "f32[196, 384][384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg150_1, %mm_default_6), kwargs = {})
#   %view_243 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_6, [1, 14, 14, 384]), kwargs = {})
#   %add_110 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_106, %view_243), kwargs = {})
#   return %add_110
triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_45 = async_compile.triton('triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_45', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_45', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1508352}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_45(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, XBLOCK : tl.constexpr):
    xnumel = 75264
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x3 = xindex
    x0 = (xindex % 384)
    x1 = ((xindex // 384) % 14)
    x2 = xindex // 5376
    tmp0 = tl.load(in_out_ptr0 + (x3), xmask)
    tmp1 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tl.load(in_ptr1 + (x0 + 384*(((11 + x1) % 7)) + 2688*(((11 + x2) % 7)) + 18816*((((11 + x1) // 7) % 2)) + 37632*((((11 + x2) // 7) % 2))), xmask)
    tmp5 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp6 = tl.load(in_ptr3 + (x3), xmask)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tl.store(in_out_ptr0 + (x3), tmp8, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/dj/cdja63bndnwtgjk6t6sdcaa6dc7zh7fhnjaiwoau7jtnyqawumwa.py
# Topologically Sorted Source Nodes: [x0_2, x1_2, x2_2, x3_2, x_129, x_130], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x0_2 => slice_362, slice_363
#   x1_2 => slice_364, slice_365
#   x2_2 => slice_366, slice_367
#   x3_2 => slice_368, slice_369
#   x_129 => cat_2
#   x_130 => add_111, add_112, mul_86, mul_87, rsqrt_23, sub_38, var_mean_23
# Graph fragment:
#   %add_110 : Tensor "f32[1, 14, 14, 384][75264, 5376, 384, 1]cuda:0" = PlaceHolder[target=add_110]
#   %getitem_47 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_47]
#   %buf269 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf269]
#   %mul_86 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0" = PlaceHolder[target=mul_86]
#   %arg151_1 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=arg151_1]
#   %arg152_1 : Tensor "f32[1536][1]cuda:0" = PlaceHolder[target=arg152_1]
#   %slice_362 : Tensor "f32[1, 7, 14, 384][75264, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_110, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_363 : Tensor "f32[1, 7, 7, 384][75264, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_362, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_364 : Tensor "f32[1, 7, 14, 384][75264, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_110, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_365 : Tensor "f32[1, 7, 7, 384][75264, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_364, 2, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_366 : Tensor "f32[1, 7, 14, 384][75264, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_110, 1, 0, 9223372036854775807, 2), kwargs = {})
#   %slice_367 : Tensor "f32[1, 7, 7, 384][75264, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_366, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_368 : Tensor "f32[1, 7, 14, 384][75264, 10752, 384, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%add_110, 1, 1, 9223372036854775807, 2), kwargs = {})
#   %slice_369 : Tensor "f32[1, 7, 7, 384][75264, 10752, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.slice.Tensor](args = (%slice_368, 2, 1, 9223372036854775807, 2), kwargs = {})
#   %cat_2 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.cat.default](args = ([%slice_363, %slice_365, %slice_367, %slice_369], -1), kwargs = {})
#   %var_mean_23 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%cat_2, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_38 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%cat_2, %getitem_47), kwargs = {})
#   %add_111 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_46, 1e-05), kwargs = {})
#   %rsqrt_23 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_111,), kwargs = {})
#   %mul_86 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_38, %rsqrt_23), kwargs = {})
#   %mul_87 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_86, %arg151_1), kwargs = {})
#   %add_112 : Tensor "f32[1, 7, 7, 1536][75264, 10752, 1536, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_87, %arg152_1), kwargs = {})
#   return %getitem_47,%buf269,%mul_86,%add_112
triton_red_fused_cat_native_layer_norm_slice_46 = async_compile.triton('triton_red_fused_cat_native_layer_norm_slice_46', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.reduction(
    size_hints={'x': 64, 'r0_': 2048},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_cat_native_layer_norm_slice_46', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 10, 'num_store': 1, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1818624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_cat_native_layer_norm_slice_46(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 49
    r0_numel = 1536
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x0 = (xindex % 7)
    x1 = xindex // 7
    tmp26_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp26_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp26_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    x3 = xindex
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp0 = (r0_2).to(tl.int32)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (r0_2).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1, 1], 384, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tl.load(in_ptr0 + (768*x0 + 10752*x1 + (r0_2)), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp4 >= tmp5
        tmp9 = tl.full([1, 1], 768, tl.int64)
        tmp10 = tmp4 < tmp9
        tmp11 = tmp8 & tmp10
        tmp12 = tl.load(in_ptr0 + (5376 + 768*x0 + 10752*x1 + ((-384) + r0_2)), r0_mask & tmp11 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp4 >= tmp9
        tmp14 = tl.full([1, 1], 1152, tl.int64)
        tmp15 = tmp4 < tmp14
        tmp16 = tmp13 & tmp15
        tmp17 = tl.load(in_ptr0 + (384 + 768*x0 + 10752*x1 + ((-768) + r0_2)), r0_mask & tmp16 & xmask, eviction_policy='evict_last', other=0.0)
        tmp18 = tmp0 >= tmp14
        tmp19 = tl.full([1, 1], 1536, tl.int64)
        tmp20 = tmp0 < tmp19
        tmp21 = tl.load(in_ptr0 + (5760 + 768*x0 + 10752*x1 + ((-1152) + r0_2)), r0_mask & tmp18 & xmask, eviction_policy='evict_last', other=0.0)
        tmp22 = tl.where(tmp16, tmp17, tmp21)
        tmp23 = tl.where(tmp11, tmp12, tmp22)
        tmp24 = tl.where(tmp6, tmp7, tmp23)
        tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
        tmp26_mean_next, tmp26_m2_next, tmp26_weight_next = triton_helpers.welford_reduce(
            tmp25, tmp26_mean, tmp26_m2, tmp26_weight, roffset == 0
        )
        tmp26_mean = tl.where(r0_mask & xmask, tmp26_mean_next, tmp26_mean)
        tmp26_m2 = tl.where(r0_mask & xmask, tmp26_m2_next, tmp26_m2)
        tmp26_weight = tl.where(r0_mask & xmask, tmp26_weight_next, tmp26_weight)
    tmp27, tmp28, tmp29 = triton_helpers.welford(tmp26_mean, tmp26_m2, tmp26_weight, 1)
    tmp26 = tmp27[:, None]
    tmp30 = tmp28[:, None]
    tmp31 = tmp29[:, None]
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp64 = tl.load(in_ptr1 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp66 = tl.load(in_ptr2 + (r0_2), r0_mask, eviction_policy='evict_last', other=0.0)
        tmp32 = (r0_2).to(tl.int32)
        tmp33 = tl.full([1, 1], 0, tl.int64)
        tmp34 = tmp32 >= tmp33
        tmp35 = (r0_2).to(tl.int64)
        tmp36 = (tmp35).to(tl.int64)
        tmp37 = tl.full([1, 1], 384, tl.int64)
        tmp38 = tmp36 < tmp37
        tmp39 = tl.load(in_ptr0 + (768*x0 + 10752*x1 + (r0_2)), r0_mask & tmp38 & xmask, eviction_policy='evict_last', other=0.0)
        tmp40 = tmp36 >= tmp37
        tmp41 = tl.full([1, 1], 768, tl.int64)
        tmp42 = tmp36 < tmp41
        tmp43 = tmp40 & tmp42
        tmp44 = tl.load(in_ptr0 + (5376 + 768*x0 + 10752*x1 + ((-384) + r0_2)), r0_mask & tmp43 & xmask, eviction_policy='evict_last', other=0.0)
        tmp45 = tmp36 >= tmp41
        tmp46 = tl.full([1, 1], 1152, tl.int64)
        tmp47 = tmp36 < tmp46
        tmp48 = tmp45 & tmp47
        tmp49 = tl.load(in_ptr0 + (384 + 768*x0 + 10752*x1 + ((-768) + r0_2)), r0_mask & tmp48 & xmask, eviction_policy='evict_last', other=0.0)
        tmp50 = tmp32 >= tmp46
        tmp51 = tl.full([1, 1], 1536, tl.int64)
        tmp52 = tmp32 < tmp51
        tmp53 = tl.load(in_ptr0 + (5760 + 768*x0 + 10752*x1 + ((-1152) + r0_2)), r0_mask & tmp50 & xmask, eviction_policy='evict_last', other=0.0)
        tmp54 = tl.where(tmp48, tmp49, tmp53)
        tmp55 = tl.where(tmp43, tmp44, tmp54)
        tmp56 = tl.where(tmp38, tmp39, tmp55)
        tmp57 = tmp56 - tmp26
        tmp58 = tl.full([1, 1], 1536.0, tl.float32)
        tmp59 = (tmp30 / tmp58)
        tmp60 = tl.full([1, 1], 1e-05, tl.float32)
        tmp61 = tmp59 + tmp60
        tmp62 = libdevice.rsqrt(tmp61)
        tmp63 = tmp57 * tmp62
        tmp65 = tmp63 * tmp64
        tmp67 = tmp65 + tmp66
        tl.store(in_out_ptr0 + (r0_2 + 1536*x3), tmp67, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/nk/cnktodqhs7jxyoeicdw5zl3z4ohhajcjx654rwxmx76xrqfjq7l3.py
# Topologically Sorted Source Nodes: [x_131, layer_norm_24], Original ATen: [aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_24 => add_113, add_114, mul_88, mul_89, rsqrt_24, sub_39, var_mean_24
#   x_131 => view_245
# Graph fragment:
#   %mm_2 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %getitem_49 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_49]
#   %buf275 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf275]
#   %arg154_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg154_1]
#   %arg155_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg155_1]
#   %view_245 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 7, 7, 768]), kwargs = {})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%view_245, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_39 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%view_245, %getitem_49), kwargs = {})
#   %add_113 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_48, 1e-05), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_113,), kwargs = {})
#   %mul_88 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_39, %rsqrt_24), kwargs = {})
#   %mul_89 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_88, %arg154_1), kwargs = {})
#   %add_114 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_89, %arg155_1), kwargs = {})
#   return %getitem_49,%buf275,%add_114
triton_per_fused__unsafe_view_native_layer_norm_47 = async_compile.triton('triton_per_fused__unsafe_view_native_layer_norm_47', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_native_layer_norm_47', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 457728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_native_layer_norm_47(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp23 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp25 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp1 = tl.broadcast_to(tmp0, [XBLOCK, R0_BLOCK])
    tmp3 = tl.where(r0_mask & xmask, tmp1, 0)
    tmp4 = tl.broadcast_to(tmp1, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tmp1 - tmp9
    tmp11 = tmp10 * tmp10
    tmp12 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = tmp0 - tmp9
    tmp17 = tl.full([1, 1], 768.0, tl.float32)
    tmp18 = (tmp15 / tmp17)
    tmp19 = tl.full([1, 1], 1e-05, tl.float32)
    tmp20 = tmp18 + tmp19
    tmp21 = libdevice.rsqrt(tmp20)
    tmp22 = tmp16 * tmp21
    tmp24 = tmp22 * tmp23
    tmp26 = tmp24 + tmp25
    tl.store(out_ptr2 + (r0_1 + 768*x0), tmp26, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/vd/cvdnodtxvoefbh4dr6xpjeldkuwkjlygmvzmfpjnrufos3cvk67y.py
# Topologically Sorted Source Nodes: [qkv_20, reshape_46, qkv_21, q_20, q_21], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
# Source node to ATen node mapping:
#   q_20 => select_30
#   q_21 => mul_90
#   qkv_20 => view_250
#   qkv_21 => permute_117
#   reshape_46 => view_251
# Graph fragment:
#   %addmm_40 : Tensor "f32[49, 2304][2304, 1]cuda:0" = PlaceHolder[target=addmm_40]
#   %view_250 : Tensor "f32[1, 49, 2304][112896, 2304, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_40, [1, 49, 2304]), kwargs = {})
#   %view_251 : Tensor "f32[1, 49, 3, 24, 32][112896, 2304, 768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_250, [1, 49, 3, 24, 32]), kwargs = {})
#   %permute_117 : Tensor "f32[3, 1, 24, 49, 32][768, 112896, 32, 2304, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.permute.default](args = (%view_251, [2, 0, 3, 1, 4]), kwargs = {})
#   %select_30 : Tensor "f32[1, 24, 49, 32][112896, 32, 2304, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.select.int](args = (%permute_117, 0, 0), kwargs = {})
#   %mul_90 : Tensor "f32[1, 24, 49, 32][37632, 32, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%select_30, 0.1767766952966369), kwargs = {})
#   return %expand_40
triton_poi_fused__unsafe_view_mul_permute_select_view_48 = async_compile.triton('triton_poi_fused__unsafe_view_mul_permute_select_view_48', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_mul_permute_select_view_48', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 451584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_permute_select_view_48(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 49)
    x2 = xindex // 1568
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2 + 2304*x1), xmask)
    tmp1 = tl.full([1], 0.1767766952966369, tl.float32)
    tmp2 = tmp0 * tmp1
    tl.store(out_ptr0 + (x3), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bf/cbfc4iktfwvdet7t4rgljhyf4wyyv3vbdv2s47hahq33v2rmdvds.py
# Topologically Sorted Source Nodes: [attn_55, relative_position_bias_30, relative_position_bias_31, permute_46, contiguous_20, relative_position_bias_32, attn_56, attn_57], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
# Source node to ATen node mapping:
#   attn_55 => view_254
#   attn_56 => add_115
#   attn_57 => div_10, exp_default_1, sub_tensor_1
#   contiguous_20 => clone_76
#   permute_46 => permute_114
#   relative_position_bias_30 => index_30
#   relative_position_bias_31 => view_246
#   relative_position_bias_32 => unsqueeze_30
# Graph fragment:
#   %bmm_20 : Tensor "f32[24, 49, 49][2401, 49, 1]cuda:0" = PlaceHolder[target=bmm_20]
#   %arg157_1 : Tensor "i64[2401][1]cuda:0" = PlaceHolder[target=arg157_1]
#   %arg156_1 : Tensor "f32[169, 24][24, 1]cuda:0" = PlaceHolder[target=arg156_1]
#   %getitem_60 : Tensor "f32[1, 24, 49, 1][1184, 49, 1, 1184]cuda:0" = PlaceHolder[target=getitem_60]
#   %getitem_61 : Tensor "f32[1, 24, 49, 1][1184, 49, 1, 1184]cuda:0" = PlaceHolder[target=getitem_61]
#   %view_254 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_20, [1, 24, 49, 49]), kwargs = {})
#   %index_30 : Tensor "f32[2401, 24][24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%arg156_1, [%arg157_1]), kwargs = {})
#   %view_246 : Tensor "f32[49, 49, 24][1176, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%index_30, [49, 49, -1]), kwargs = {})
#   %permute_114 : Tensor "f32[24, 49, 49][1, 1176, 24]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_246, [2, 0, 1]), kwargs = {})
#   %clone_76 : Tensor "f32[24, 49, 49][2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_114,), kwargs = {memory_format: torch.contiguous_format})
#   %unsqueeze_30 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%clone_76, 0), kwargs = {})
#   %add_115 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_254, %unsqueeze_30), kwargs = {})
#   %prepare_softmax_online_default_1 : [num_users=2] = call_function[target=torch.ops.prims.prepare_softmax_online.default](args = (%add_115, -1), kwargs = {})
#   %sub_tensor_1 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_115, %getitem_60), kwargs = {})
#   %exp_default_1 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%sub_tensor_1,), kwargs = {})
#   %div_10 : Tensor "f32[1, 24, 49, 49][57624, 2401, 49, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp_default_1, %getitem_61), kwargs = {})
#   return %getitem_60,%getitem_61,%expand_42
triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49 = async_compile.triton('triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 64},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*i64', 'in_ptr2': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 710696}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49(in_ptr0, in_ptr1, in_ptr2, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 1176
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
    x3 = xindex
    x0 = (xindex % 49)
    x1 = xindex // 49
    tmp0 = tl.load(in_ptr0 + (r0_2 + 49*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_2 + 49*x0), r0_mask & xmask, eviction_policy='evict_last', other=0.0)
    tmp2 = (tl.full([1, 1], 169, tl.int32)).to(tl.int32)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp1 < 0
    tmp5 = tl.where(tmp4, tmp3, tmp1)
    tl.device_assert(((0 <= tmp5) & (tmp5 < 169)) | ~(r0_mask & xmask), "index out of bounds: 0 <= tmp5 < 169")
    tmp7 = tl.load(in_ptr2 + (x1 + 24*tmp5), r0_mask & xmask, eviction_policy='evict_last')
    tmp8 = tmp0 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(r0_mask & xmask, tmp11, float("-inf"))
    tmp14 = triton_helpers.fmax2(tmp13, 1)[:, None].to(tl.float32)
    tmp15 = tmp9 - tmp14
    tmp16 = libdevice.exp(tmp15)
    tmp17 = tl.broadcast_to(tmp16, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(r0_mask & xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = tmp8 - tmp14
    tmp22 = libdevice.exp(tmp21)
    tmp23 = (tmp22 / tmp20)
    tl.store(out_ptr2 + (r0_2 + 49*x0 + 2432*x1), tmp23, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/bo/cbovpt36gtttlswssuzxxwnt2gp5jj5vccvabiqizgt3ujmtyllb.py
# Topologically Sorted Source Nodes: [matmul_21, transpose_21, x_135], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_21 => view_257
#   transpose_21 => permute_119
#   x_135 => clone_77
# Graph fragment:
#   %bmm_21 : Tensor "f32[24, 49, 32][1568, 32, 1]cuda:0" = PlaceHolder[target=bmm_21]
#   %view_257 : Tensor "f32[1, 24, 49, 32][37632, 1568, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_21, [1, 24, 49, 32]), kwargs = {})
#   %permute_119 : Tensor "f32[1, 49, 24, 32][37632, 32, 1568, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_257, [0, 2, 1, 3]), kwargs = {})
#   %clone_77 : Tensor "f32[1, 49, 24, 32][37632, 768, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_119,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_77
triton_poi_fused_clone_transpose_view_50 = async_compile.triton('triton_poi_fused_clone_transpose_view_50', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_50', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 451584}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_50(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37632
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 32)
    x1 = ((xindex // 32) % 24)
    x2 = xindex // 768
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 32*x2 + 1568*x1), xmask)
    tl.store(out_ptr0 + (x3), tmp0, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/eg/cegmkhqs3so64lp6ttlhitoh4qfvcowtz2jxvzuhjyuyrjg3shvo.py
# Topologically Sorted Source Nodes: [x_131, x_136, x_138, permute_49, x_139, x_141, layer_norm_25], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   layer_norm_25 => add_117, add_118, mul_91, mul_92, rsqrt_25, sub_41, var_mean_25
#   permute_49 => permute_121
#   x_131 => view_245
#   x_136 => add_tensor_5, view_260
#   x_138 => view_261
#   x_139 => view_262
#   x_141 => add_116
# Graph fragment:
#   %mm_2 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %arg161_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %mm_default_5 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %getitem_51 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_51]
#   %buf288 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf288]
#   %arg162_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg162_1]
#   %arg163_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg163_1]
#   %view_245 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 7, 7, 768]), kwargs = {})
#   %add_tensor_5 : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg161_1, %mm_default_5), kwargs = {})
#   %view_260 : Tensor "f32[1, 49, 768][37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 49, 768]), kwargs = {})
#   %view_261 : Tensor "f32[1, 1, 1, 7, 7, 768][37632, 37632, 37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_260, [1, 1, 1, 7, 7, 768]), kwargs = {})
#   %permute_121 : Tensor "f32[1, 1, 7, 1, 7, 768][37632, 37632, 5376, 37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_261, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %view_262 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_121, [1, 7, 7, 768]), kwargs = {})
#   %add_116 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_245, %view_262), kwargs = {})
#   %var_mean_25 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_116, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_41 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_116, %getitem_51), kwargs = {})
#   %add_117 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_50, 1e-05), kwargs = {})
#   %rsqrt_25 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_117,), kwargs = {})
#   %mul_91 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_41, %rsqrt_25), kwargs = {})
#   %mul_92 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_91, %arg162_1), kwargs = {})
#   %add_118 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_92, %arg163_1), kwargs = {})
#   return %getitem_51,%buf288,%add_118
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 611328}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp5 = tl.broadcast_to(tmp4, [XBLOCK, R0_BLOCK])
    tmp7 = tl.where(r0_mask & xmask, tmp5, 0)
    tmp8 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tmp5 - tmp13
    tmp15 = tmp14 * tmp14
    tmp16 = tl.broadcast_to(tmp15, [XBLOCK, R0_BLOCK])
    tmp18 = tl.where(r0_mask & xmask, tmp16, 0)
    tmp19 = tl.sum(tmp18, 1)[:, None].to(tl.float32)
    tmp20 = tmp4 - tmp13
    tmp21 = tl.full([1, 1], 768.0, tl.float32)
    tmp22 = (tmp19 / tmp21)
    tmp23 = tl.full([1, 1], 1e-05, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 768*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ni/cnilqgc324q6hvhkioueyt7plgyed76wwtdu4lc5p7bkov7qktgo.py
# Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   input_54 => add_tensor_4, view_264
#   input_55 => add_119, erf_10, mul_93, mul_94, mul_95
# Graph fragment:
#   %arg165_1 : Tensor "f32[3072][1]cuda:0" = PlaceHolder[target=arg165_1]
#   %mm_default_4 : Tensor "f32[49, 3072][3072, 1]cuda:0" = PlaceHolder[target=mm_default_4]
#   %add_tensor_4 : Tensor "f32[49, 3072][3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg165_1, %mm_default_4), kwargs = {})
#   %view_264 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_4, [1, 7, 7, 3072]), kwargs = {})
#   %mul_93 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_264, 0.5), kwargs = {})
#   %mul_94 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_264, 0.7071067811865476), kwargs = {})
#   %erf_10 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_94,), kwargs = {})
#   %add_119 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf_10, 1), kwargs = {})
#   %mul_95 : Tensor "f32[1, 7, 7, 3072][150528, 21504, 3072, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_93, %add_119), kwargs = {})
#   return %mul_95
triton_poi_fused__unsafe_view_addmm_gelu_52 = async_compile.triton('triton_poi_fused__unsafe_view_addmm_gelu_52', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_52', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1818624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_52(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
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


# kernel path: /workspace/work/survey/cache/6v/c6v4l6ortwektj7w3atiorzq3jbd375rnfyujilspdm2vep66ilh.py
# Topologically Sorted Source Nodes: [x_131, x_136, x_138, permute_49, x_139, x_141, input_57, x_142, layer_norm_26], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_57 => add_tensor_3, view_266
#   layer_norm_26 => add_121, add_122, mul_96, mul_97, rsqrt_26, sub_42, var_mean_26
#   permute_49 => permute_121
#   x_131 => view_245
#   x_136 => add_tensor_5, view_260
#   x_138 => view_261
#   x_139 => view_262
#   x_141 => add_116
#   x_142 => add_120
# Graph fragment:
#   %mm_2 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %arg161_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg161_1]
#   %mm_default_5 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_5]
#   %arg167_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg167_1]
#   %mm_default_3 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %add_120 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0" = PlaceHolder[target=add_120]
#   %getitem_53 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_53]
#   %buf296 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf296]
#   %arg168_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg168_1]
#   %arg169_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg169_1]
#   %view_245 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [1, 7, 7, 768]), kwargs = {})
#   %add_tensor_5 : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg161_1, %mm_default_5), kwargs = {})
#   %view_260 : Tensor "f32[1, 49, 768][37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_5, [1, 49, 768]), kwargs = {})
#   %view_261 : Tensor "f32[1, 1, 1, 7, 7, 768][37632, 37632, 37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_260, [1, 1, 1, 7, 7, 768]), kwargs = {})
#   %permute_121 : Tensor "f32[1, 1, 7, 1, 7, 768][37632, 37632, 5376, 37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_261, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %view_262 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_121, [1, 7, 7, 768]), kwargs = {})
#   %add_116 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%view_245, %view_262), kwargs = {})
#   %add_tensor_3 : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg167_1, %mm_default_3), kwargs = {})
#   %view_266 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [1, 7, 7, 768]), kwargs = {})
#   %add_120 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_116, %view_266), kwargs = {})
#   %var_mean_26 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_120, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_42 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_120, %getitem_53), kwargs = {})
#   %add_121 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_52, 1e-05), kwargs = {})
#   %rsqrt_26 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_121,), kwargs = {})
#   %mul_96 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_42, %rsqrt_26), kwargs = {})
#   %mul_97 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_96, %arg168_1), kwargs = {})
#   %add_122 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_97, %arg169_1), kwargs = {})
#   return %add_120,%getitem_53,%buf296,%add_122
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_53 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_53', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_53', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1065984}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_53(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp2 = tl.load(in_ptr1 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 768.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-05, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 768*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/67/c67xavyqivr6nerbjzpfeon4vl2irmdxvfcynlthgwpeprtwitmv.py
# Topologically Sorted Source Nodes: [x_147, x_149, permute_53, x_150, x_152, input_62, x_153, x_154], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   input_62 => add_tensor, view_287
#   permute_53 => permute_131
#   x_147 => add_tensor_2, view_281
#   x_149 => view_282
#   x_150 => view_283
#   x_152 => add_124
#   x_153 => add_128
#   x_154 => var_mean_28
# Graph fragment:
#   %add_120 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0" = PlaceHolder[target=add_120]
#   %arg175_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg175_1]
#   %mm_default_2 : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %arg181_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg181_1]
#   %mm_default : Tensor "f32[49, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_128 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0" = PlaceHolder[target=add_128]
#   %add_tensor_2 : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg175_1, %mm_default_2), kwargs = {})
#   %view_281 : Tensor "f32[1, 49, 768][37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [1, 49, 768]), kwargs = {})
#   %view_282 : Tensor "f32[1, 1, 1, 7, 7, 768][37632, 37632, 37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_281, [1, 1, 1, 7, 7, 768]), kwargs = {})
#   %permute_131 : Tensor "f32[1, 1, 7, 1, 7, 768][37632, 37632, 5376, 37632, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_282, [0, 1, 3, 2, 4, 5]), kwargs = {})
#   %view_283 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%permute_131, [1, 7, 7, 768]), kwargs = {})
#   %add_124 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_120, %view_283), kwargs = {})
#   %add_tensor : Tensor "f32[49, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg181_1, %mm_default), kwargs = {})
#   %view_287 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 7, 7, 768]), kwargs = {})
#   %add_128 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_124, %view_287), kwargs = {})
#   %var_mean_28 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_128, [3]), kwargs = {correction: 0, keepdim: True})
#   return %add_128,%getitem_57,%buf317
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_54 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_54', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_54', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 3, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 784, 'r0_': 758784}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_54(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    tmp2 = tl.load(in_ptr1 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 768*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp1 + tmp2
    tmp4 = tmp0 + tmp3
    tmp7 = tmp5 + tmp6
    tmp8 = tmp4 + tmp7
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(r0_mask & xmask, tmp9, 0)
    tmp12 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp14 = tl.where(r0_mask & xmask, tmp12, 0)
    tmp15 = tl.sum(tmp14, 1)[:, None].to(tl.float32)
    tmp16 = (tl.full([1, 1], 768, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tl.store(in_out_ptr0 + (r0_1 + 768*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr0 + (x0), tmp17, xmask)
    tl.store(out_ptr1 + (x0), tmp23, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/6t/c6tsk33y64but5khoh4iqi7jy2dbe4azeqlumfet7xr3viphm6ap.py
# Topologically Sorted Source Nodes: [x_154, x_155, x_156], Original ATen: [aten.native_layer_norm, aten.permute, aten.mean]
# Source node to ATen node mapping:
#   x_154 => add_129, add_130, mul_104, mul_105, rsqrt_28, sub_45, var_mean_28
#   x_155 => permute_134
#   x_156 => mean
# Graph fragment:
#   %add_128 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0" = PlaceHolder[target=add_128]
#   %getitem_57 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=getitem_57]
#   %buf317 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 49]cuda:0" = PlaceHolder[target=buf317]
#   %arg182_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg182_1]
#   %arg183_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg183_1]
#   %buf319 : Tensor "f32[1, 768, 1, 1][768, 1, 768, 768]cuda:0" = PlaceHolder[target=buf319]
#   %var_mean_28 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_128, [3]), kwargs = {correction: 0, keepdim: True})
#   %sub_45 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_128, %getitem_57), kwargs = {})
#   %add_129 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_56, 1e-05), kwargs = {})
#   %rsqrt_28 : Tensor "f32[1, 7, 7, 1][49, 7, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_129,), kwargs = {})
#   %mul_104 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_45, %rsqrt_28), kwargs = {})
#   %mul_105 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_104, %arg182_1), kwargs = {})
#   %add_130 : Tensor "f32[1, 7, 7, 768][37632, 5376, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_105, %arg183_1), kwargs = {})
#   %permute_134 : Tensor "f32[1, 768, 7, 7][37632, 1, 5376, 768]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%add_130, [0, 3, 1, 2]), kwargs = {})
#   %mean : Tensor "f32[1, 768, 1, 1][768, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%permute_134, [-1, -2], True), kwargs = {})
#   return %buf319,%mean
triton_per_fused_mean_native_layer_norm_permute_55 = async_compile.triton('triton_per_fused_mean_native_layer_norm_permute_55', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_mean_native_layer_norm_permute_55', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 162816, 'r0_': 392}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_mean_native_layer_norm_permute_55(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, xnumel, r0_numel, XBLOCK : tl.constexpr):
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
    r0_1 = r0_index
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 768*r0_1), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp12 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 - tmp1
    tmp4 = tl.full([1, 1], 768.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1, 1], 1e-05, tl.float32)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1 = args
        args.clear()
        assert_size_stride(arg2_1, (1, 3, 224, 224), (3, 1, 672, 3), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg2_1 = copy_if_misaligned(arg2_1)
            buf0 = empty_strided_cuda((1, 3, 224, 224), (150528, 50176, 224, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_convolution_0.run(arg2_1, buf0, 3, 50176, stream=raw_stream0)
            del arg2_1
            assert_size_stride(arg0_1, (96, 3, 4, 4), (48, 16, 4, 1), 'input')
            # Topologically Sorted Source Nodes: [input_1], Original ATen: [aten.convolution]
            buf1 = extern_kernels.convolution(buf0, arg0_1, stride=(4, 4), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf1, (1, 96, 56, 56), (301056, 3136, 56, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg0_1
            del buf0
            assert_size_stride_grouped((arg1_1, arg3_1, arg4_1, arg5_1, arg6_1), ((96, ), (96, ), (96, ), (96, ), (96, )), ((1, ), (1, ), (1, ), (1, ), (1, )), 'input')
            buf5 = reinterpret_tensor(buf1, (1, 56, 56, 96), (301056, 56, 1, 3136), 0); del buf1  # reuse
            buf9 = empty_strided_cuda((1, 8, 8, 7, 7, 96), (301056, 37632, 4704, 672, 96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_1, input_2, input_3, layer_norm_1, x_1, permute_2, x_2], Original ATen: [aten.convolution, aten.permute, aten.native_layer_norm, aten.view, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_clone_convolution_native_layer_norm_permute_view_1.run(buf5, arg1_1, arg3_1, arg4_1, arg5_1, arg6_1, buf9, 3136, 96, stream=raw_stream0)
            del arg1_1
            del arg3_1
            del arg4_1
            del arg5_1
            del arg6_1
            assert_size_stride(arg9_1, (288, 96), (96, 1), 'input')
            buf10 = empty_strided_cuda((3136, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_1, x_1, permute_2, x_2, qkv], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf9, (3136, 96), (96, 1), 0), reinterpret_tensor(arg9_1, (96, 288), (1, 96), 0), out=buf10)
            del arg9_1
            assert_size_stride(arg11_1, (288, ), (1, ), 'input')
            buf11 = reinterpret_tensor(buf9, (64, 3, 49, 32), (4704, 1568, 32, 1), 0); del buf9  # reuse
            # Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, q, q_1, attn], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2.run(arg11_1, buf10, buf11, 301056, stream=raw_stream0)
            buf12 = empty_strided_cuda((64, 3, 32, 49), (4704, 1568, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, k, transpose, attn], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3.run(arg11_1, buf10, buf12, 6144, 49, stream=raw_stream0)
            buf13 = empty_strided_cuda((192, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, q, q_1, attn, k, transpose], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf11, (192, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf12, (192, 32, 49), (1568, 49, 1), 0), out=buf13)
            assert_size_stride_grouped((arg8_1, arg7_1), ((2401, ), (169, 3)), ((1, ), (3, 1)), 'input')
            buf16 = empty_strided_cuda((64, 3, 49, 49), (7296, 2432, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn, relative_position_bias, relative_position_bias_1, permute_1, contiguous, relative_position_bias_2, attn_1, attn_2], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_4.run(buf13, arg8_1, arg7_1, buf16, 9408, 49, stream=raw_stream0)
            del arg7_1
            del arg8_1
            del buf13
            buf17 = reinterpret_tensor(buf12, (64, 3, 49, 32), (4704, 1568, 32, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, v, matmul_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5.run(arg11_1, buf10, buf17, 301056, stream=raw_stream0)
            del arg11_1
            del buf10
            buf18 = reinterpret_tensor(buf11, (192, 49, 32), (1568, 32, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [qkv, reshape_1, qkv_1, attn, relative_position_bias, relative_position_bias_1, permute_1, contiguous, relative_position_bias_2, attn_1, attn_2, matmul_1, v], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf16, (192, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf17, (192, 49, 32), (1568, 32, 1), 0), out=buf18)
            del buf16
            buf19 = reinterpret_tensor(buf17, (64, 49, 3, 32), (4704, 96, 32, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, transpose_1, x_3], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_6.run(buf18, buf19, 301056, stream=raw_stream0)
            assert_size_stride(arg10_1, (96, 96), (96, 1), 'input')
            buf20 = reinterpret_tensor(buf18, (3136, 96), (96, 1), 0); del buf18  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, transpose_1, x_3, x_4], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf19, (3136, 96), (96, 1), 0), reinterpret_tensor(arg10_1, (96, 96), (1, 96), 0), out=buf20)
            del arg10_1
            assert_size_stride_grouped((arg12_1, arg13_1, arg14_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf24 = reinterpret_tensor(buf19, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf19  # reuse
            # Topologically Sorted Source Nodes: [x_4, x_6, permute_4, x_7, x_9, layer_norm_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_7.run(buf5, arg12_1, buf20, arg13_1, arg14_1, buf24, 3136, 96, stream=raw_stream0)
            del arg13_1
            del arg14_1
            assert_size_stride(arg15_1, (384, 96), (96, 1), 'input')
            buf25 = empty_strided_cuda((3136, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_4, x_6, permute_4, x_7, x_9, layer_norm_2, input_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf24, (3136, 96), (96, 1), 0), reinterpret_tensor(arg15_1, (96, 384), (1, 96), 0), out=buf25)
            del arg15_1
            del buf24
            assert_size_stride(arg16_1, (384, ), (1, ), 'input')
            buf26 = reinterpret_tensor(buf25, (1, 56, 56, 384), (1204224, 21504, 384, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [input_4, input_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_8.run(buf26, arg16_1, 1204224, stream=raw_stream0)
            del arg16_1
            assert_size_stride(arg17_1, (96, 384), (384, 1), 'input')
            buf27 = empty_strided_cuda((3136, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_4, input_5, input_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf26, (3136, 384), (384, 1), 0), reinterpret_tensor(arg17_1, (384, 96), (1, 384), 0), out=buf27)
            del arg17_1
            del buf26
            assert_size_stride(arg18_1, (96, ), (1, ), 'input')
            buf28 = reinterpret_tensor(buf27, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf27  # reuse
            buf29 = empty_strided_cuda((1, 56, 56, 1), (3136, 56, 1, 3136), torch.float32)
            buf30 = empty_strided_cuda((1, 56, 56, 1), (3136, 56, 1, 3136), torch.float32)
            # Topologically Sorted Source Nodes: [x_4, x_6, permute_4, x_7, x_9, input_7, x_10, layer_norm_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_9.run(buf28, buf5, arg12_1, buf20, arg18_1, buf29, buf30, 3136, 96, stream=raw_stream0)
            del arg12_1
            del arg18_1
            assert_size_stride_grouped((arg19_1, arg20_1), ((96, ), (96, )), ((1, ), (1, )), 'input')
            buf32 = reinterpret_tensor(buf5, (1, 8, 8, 7, 7, 96), (301056, 37632, 4704, 672, 96, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_3, x_12, x_13, permute_6, x_14], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_layer_norm_permute_roll_view_10.run(buf28, buf29, buf30, arg19_1, arg20_1, buf32, 301056, stream=raw_stream0)
            del arg19_1
            del arg20_1
            del buf29
            assert_size_stride(arg23_1, (288, 96), (96, 1), 'input')
            buf33 = empty_strided_cuda((3136, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [layer_norm_3, x_12, x_13, permute_6, x_14, qkv_2], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf32, (3136, 96), (96, 1), 0), reinterpret_tensor(arg23_1, (96, 288), (1, 96), 0), out=buf33)
            del arg23_1
            assert_size_stride(arg25_1, (288, ), (1, ), 'input')
            buf34 = reinterpret_tensor(buf32, (64, 3, 49, 32), (4704, 1568, 32, 1), 0); del buf32  # reuse
            # Topologically Sorted Source Nodes: [qkv_2, reshape_5, qkv_3, q_2, q_3, attn_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_2.run(arg25_1, buf33, buf34, 301056, stream=raw_stream0)
            buf35 = reinterpret_tensor(buf20, (64, 3, 32, 49), (4704, 1568, 49, 1), 0); del buf20  # reuse
            # Topologically Sorted Source Nodes: [qkv_2, reshape_5, qkv_3, k_1, transpose_2, attn_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_3.run(arg25_1, buf33, buf35, 6144, 49, stream=raw_stream0)
            buf36 = empty_strided_cuda((192, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_2, reshape_5, qkv_3, q_2, q_3, attn_4, k_1, transpose_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf34, (192, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf35, (192, 32, 49), (1568, 49, 1), 0), out=buf36)
            del buf34
            buf37 = reinterpret_tensor(buf30, (56, 56), (56, 1), 0); del buf30  # reuse
            buf38 = buf37; del buf37  # reuse
            buf39 = reinterpret_tensor(buf38, (8, 8, 7, 7), (392, 7, 56, 1), 0); del buf38  # reuse
            # Topologically Sorted Source Nodes: [attn_mask, setitem, setitem_1, setitem_2, setitem_3, setitem_4, setitem_5, setitem_6, setitem_7, setitem_8, attn_mask_2], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_fill_new_zeros_permute_view_11.run(buf39, 3136, stream=raw_stream0)
            assert_size_stride_grouped((arg22_1, arg21_1), ((2401, ), (169, 3)), ((1, ), (3, 1)), 'input')
            buf40 = empty_strided_cuda((1, 64, 3, 49, 49), (466944, 7296, 2432, 49, 1), torch.float32)
            buf43 = reinterpret_tensor(buf40, (64, 3, 49, 49), (7296, 2432, 49, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [attn_4, relative_position_bias_3, relative_position_bias_4, permute_5, contiguous_2, relative_position_bias_5, attn_5, attn_6, setitem_5, setitem_6, setitem_7, setitem_8, attn_mask_2, unsqueeze_2, unsqueeze_3, attn_mask_3, eq, attn_mask_4, ne, masked_fill, unsqueeze_4, unsqueeze_5, attn_7, attn_8, attn_9], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_12.run(buf43, buf36, arg22_1, arg21_1, buf39, 9408, 49, stream=raw_stream0)
            del arg21_1
            del arg22_1
            del buf36
            del buf39
            buf44 = reinterpret_tensor(buf35, (64, 3, 49, 32), (4704, 1568, 32, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [qkv_2, reshape_5, qkv_3, v_1, matmul_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_5.run(arg25_1, buf33, buf44, 301056, stream=raw_stream0)
            del arg25_1
            del buf33
            buf45 = empty_strided_cuda((192, 49, 32), (1568, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_2, reshape_5, qkv_3, attn_4, relative_position_bias_3, relative_position_bias_4, permute_5, contiguous_2, relative_position_bias_5, attn_5, attn_6, setitem_5, setitem_6, setitem_7, setitem_8, attn_mask_2, unsqueeze_2, unsqueeze_3, attn_mask_3, eq, attn_mask_4, ne, masked_fill, unsqueeze_4, unsqueeze_5, attn_7, attn_8, attn_9, matmul_3, v_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten.sub, aten.eq, aten.masked_fill, aten.ne, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf43, (192, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf44, (192, 49, 32), (1568, 32, 1), 0), out=buf45)
            del buf43
            buf46 = reinterpret_tensor(buf44, (64, 49, 3, 32), (4704, 96, 32, 1), 0); del buf44  # reuse
            # Topologically Sorted Source Nodes: [matmul_3, transpose_3, x_15], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_6.run(buf45, buf46, 301056, stream=raw_stream0)
            assert_size_stride(arg24_1, (96, 96), (96, 1), 'input')
            buf47 = reinterpret_tensor(buf45, (3136, 96), (96, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [matmul_3, transpose_3, x_15, x_16], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf46, (3136, 96), (96, 1), 0), reinterpret_tensor(arg24_1, (96, 96), (1, 96), 0), out=buf47)
            del arg24_1
            assert_size_stride_grouped((arg26_1, arg27_1, arg28_1), ((96, ), (96, ), (96, )), ((1, ), (1, ), (1, )), 'input')
            buf51 = reinterpret_tensor(buf46, (1, 56, 56, 96), (301056, 5376, 96, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [x_16, x_18, permute_9, x_19, x_20, x_22, layer_norm_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_13.run(buf28, arg26_1, buf47, arg27_1, arg28_1, buf51, 3136, 96, stream=raw_stream0)
            del arg27_1
            del arg28_1
            assert_size_stride(arg29_1, (384, 96), (96, 1), 'input')
            buf52 = empty_strided_cuda((3136, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_16, x_18, permute_9, x_19, x_20, x_22, layer_norm_4, input_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf51, (3136, 96), (96, 1), 0), reinterpret_tensor(arg29_1, (96, 384), (1, 96), 0), out=buf52)
            del arg29_1
            del buf51
            assert_size_stride(arg30_1, (384, ), (1, ), 'input')
            buf53 = reinterpret_tensor(buf52, (1, 56, 56, 384), (1204224, 21504, 384, 1), 0); del buf52  # reuse
            # Topologically Sorted Source Nodes: [input_9, input_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_8.run(buf53, arg30_1, 1204224, stream=raw_stream0)
            del arg30_1
            assert_size_stride(arg31_1, (96, 384), (384, 1), 'input')
            buf54 = empty_strided_cuda((3136, 96), (96, 1), torch.float32)
            # Topologically Sorted Source Nodes: [input_9, input_10, input_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf53, (3136, 384), (384, 1), 0), reinterpret_tensor(arg31_1, (384, 96), (1, 384), 0), out=buf54)
            del arg31_1
            del buf53
            assert_size_stride(arg32_1, (96, ), (1, ), 'input')
            buf55 = buf28; del buf28  # reuse
            # Topologically Sorted Source Nodes: [x_16, x_18, permute_9, x_19, x_20, x_22, input_12, x_23], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_14.run(buf55, arg26_1, buf47, arg32_1, buf54, 301056, stream=raw_stream0)
            del arg26_1
            del arg32_1
            del buf47
            assert_size_stride_grouped((arg33_1, arg34_1), ((384, ), (384, )), ((1, ), (1, )), 'input')
            buf59 = reinterpret_tensor(buf54, (1, 28, 28, 384), (301056, 10752, 384, 1), 0); del buf54  # reuse
            buf60 = buf59; del buf59  # reuse
            # Topologically Sorted Source Nodes: [x0, x1, x2, x3, x_25, x_26], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cat_native_layer_norm_slice_15.run(buf60, buf55, arg33_1, arg34_1, 784, 384, stream=raw_stream0)
            del arg33_1
            del arg34_1
            del buf55
            assert_size_stride(arg35_1, (192, 384), (384, 1), 'input')
            buf61 = empty_strided_cuda((784, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_26, x_27], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf60, (784, 384), (384, 1), 0), reinterpret_tensor(arg35_1, (384, 192), (1, 384), 0), out=buf61)
            del arg35_1
            assert_size_stride_grouped((arg36_1, arg37_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf65 = empty_strided_cuda((1, 4, 4, 7, 7, 192), (150528, 37632, 9408, 1344, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_27, layer_norm_6, x_29, permute_11, x_30], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_16.run(buf61, arg36_1, arg37_1, buf65, 784, 192, stream=raw_stream0)
            del arg36_1
            del arg37_1
            assert_size_stride(arg40_1, (576, 192), (192, 1), 'input')
            buf66 = empty_strided_cuda((784, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_27, layer_norm_6, x_29, permute_11, x_30, qkv_4], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf65, (784, 192), (192, 1), 0), reinterpret_tensor(arg40_1, (192, 576), (1, 192), 0), out=buf66)
            del arg40_1
            assert_size_stride(arg42_1, (576, ), (1, ), 'input')
            buf67 = reinterpret_tensor(buf65, (16, 6, 49, 32), (9408, 1568, 32, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, q_4, q_5, attn_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17.run(arg42_1, buf66, buf67, 150528, stream=raw_stream0)
            buf68 = empty_strided_cuda((16, 6, 32, 49), (9408, 1568, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, k_2, transpose_4, attn_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18.run(arg42_1, buf66, buf68, 3072, 49, stream=raw_stream0)
            buf69 = empty_strided_cuda((96, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, q_4, q_5, attn_11, k_2, transpose_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf67, (96, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf68, (96, 32, 49), (1568, 49, 1), 0), out=buf69)
            assert_size_stride_grouped((arg39_1, arg38_1), ((2401, ), (169, 6)), ((1, ), (6, 1)), 'input')
            buf72 = empty_strided_cuda((16, 6, 49, 49), (14592, 2432, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_11, relative_position_bias_6, relative_position_bias_7, permute_10, contiguous_4, relative_position_bias_8, attn_12, attn_13], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_19.run(buf69, arg39_1, arg38_1, buf72, 4704, 49, stream=raw_stream0)
            del arg38_1
            del arg39_1
            buf73 = reinterpret_tensor(buf68, (16, 6, 49, 32), (9408, 1568, 32, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, v_2, matmul_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20.run(arg42_1, buf66, buf73, 150528, stream=raw_stream0)
            del arg42_1
            buf74 = reinterpret_tensor(buf67, (96, 49, 32), (1568, 32, 1), 0); del buf67  # reuse
            # Topologically Sorted Source Nodes: [qkv_4, reshape_10, qkv_5, attn_11, relative_position_bias_6, relative_position_bias_7, permute_10, contiguous_4, relative_position_bias_8, attn_12, attn_13, matmul_5, v_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf72, (96, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf73, (96, 49, 32), (1568, 32, 1), 0), out=buf74)
            buf75 = reinterpret_tensor(buf73, (16, 49, 6, 32), (9408, 192, 32, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [matmul_5, transpose_5, x_31], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_21.run(buf74, buf75, 150528, stream=raw_stream0)
            assert_size_stride(arg41_1, (192, 192), (192, 1), 'input')
            buf76 = reinterpret_tensor(buf74, (784, 192), (192, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [matmul_5, transpose_5, x_31, x_32], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf75, (784, 192), (192, 1), 0), reinterpret_tensor(arg41_1, (192, 192), (1, 192), 0), out=buf76)
            del arg41_1
            assert_size_stride_grouped((arg43_1, arg44_1, arg45_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf80 = reinterpret_tensor(buf75, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf75  # reuse
            # Topologically Sorted Source Nodes: [x_27, x_32, x_34, permute_13, x_35, x_37, layer_norm_7], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_22.run(buf61, arg43_1, buf76, arg44_1, arg45_1, buf80, 784, 192, stream=raw_stream0)
            del arg44_1
            del arg45_1
            assert_size_stride(arg46_1, (768, 192), (192, 1), 'input')
            buf81 = empty_strided_cuda((784, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_27, x_32, x_34, permute_13, x_35, x_37, layer_norm_7, input_14], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf80, (784, 192), (192, 1), 0), reinterpret_tensor(arg46_1, (192, 768), (1, 192), 0), out=buf81)
            del arg46_1
            assert_size_stride(arg47_1, (768, ), (1, ), 'input')
            buf82 = reinterpret_tensor(buf81, (1, 28, 28, 768), (602112, 21504, 768, 1), 0); del buf81  # reuse
            # Topologically Sorted Source Nodes: [input_14, input_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_23.run(buf82, arg47_1, 602112, stream=raw_stream0)
            del arg47_1
            assert_size_stride(arg48_1, (192, 768), (768, 1), 'input')
            buf83 = reinterpret_tensor(buf80, (784, 192), (192, 1), 0); del buf80  # reuse
            # Topologically Sorted Source Nodes: [input_14, input_15, input_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf82, (784, 768), (768, 1), 0), reinterpret_tensor(arg48_1, (768, 192), (1, 768), 0), out=buf83)
            del arg48_1
            assert_size_stride(arg49_1, (192, ), (1, ), 'input')
            buf84 = reinterpret_tensor(buf61, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf61  # reuse
            buf85 = empty_strided_cuda((1, 28, 28, 1), (784, 28, 1, 784), torch.float32)
            buf86 = empty_strided_cuda((1, 28, 28, 1), (784, 28, 1, 784), torch.float32)
            # Topologically Sorted Source Nodes: [x_27, x_32, x_34, permute_13, x_35, x_37, input_17, x_38, layer_norm_8], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_24.run(buf84, arg43_1, buf76, arg49_1, buf83, buf85, buf86, 784, 192, stream=raw_stream0)
            del arg43_1
            del arg49_1
            assert_size_stride_grouped((arg50_1, arg51_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf88 = reinterpret_tensor(buf83, (1, 4, 4, 7, 7, 192), (150528, 37632, 9408, 1344, 192, 1), 0); del buf83  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_8, x_40, x_41, permute_15, x_42], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_layer_norm_permute_roll_view_25.run(buf84, buf85, buf86, arg50_1, arg51_1, buf88, 150528, stream=raw_stream0)
            del arg50_1
            del arg51_1
            del buf85
            assert_size_stride(arg54_1, (576, 192), (192, 1), 'input')
            buf89 = buf66; del buf66  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_8, x_40, x_41, permute_15, x_42, qkv_6], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf88, (784, 192), (192, 1), 0), reinterpret_tensor(arg54_1, (192, 576), (1, 192), 0), out=buf89)
            del arg54_1
            assert_size_stride(arg56_1, (576, ), (1, ), 'input')
            buf90 = reinterpret_tensor(buf88, (16, 6, 49, 32), (9408, 1568, 32, 1), 0); del buf88  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, reshape_14, qkv_7, q_6, q_7, attn_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_17.run(arg56_1, buf89, buf90, 150528, stream=raw_stream0)
            buf91 = reinterpret_tensor(buf76, (16, 6, 32, 49), (9408, 1568, 49, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, reshape_14, qkv_7, k_3, transpose_6, attn_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_18.run(arg56_1, buf89, buf91, 3072, 49, stream=raw_stream0)
            buf92 = buf69; del buf69  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, reshape_14, qkv_7, q_6, q_7, attn_15, k_3, transpose_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf90, (96, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf91, (96, 32, 49), (1568, 49, 1), 0), out=buf92)
            buf93 = reinterpret_tensor(buf86, (28, 28), (28, 1), 0); del buf86  # reuse
            buf94 = buf93; del buf93  # reuse
            buf95 = reinterpret_tensor(buf94, (4, 4, 7, 7), (196, 7, 28, 1), 0); del buf94  # reuse
            # Topologically Sorted Source Nodes: [attn_mask_5, setitem_9, setitem_10, setitem_11, setitem_12, setitem_13, setitem_14, setitem_15, setitem_16, setitem_17, attn_mask_7], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_fill_new_zeros_permute_view_26.run(buf95, 784, stream=raw_stream0)
            assert_size_stride_grouped((arg53_1, arg52_1), ((2401, ), (169, 6)), ((1, ), (6, 1)), 'input')
            buf96 = reinterpret_tensor(buf72, (1, 16, 6, 49, 49), (233472, 14592, 2432, 49, 1), 0); del buf72  # reuse
            buf99 = reinterpret_tensor(buf96, (16, 6, 49, 49), (14592, 2432, 49, 1), 0); del buf96  # reuse
            # Topologically Sorted Source Nodes: [attn_15, relative_position_bias_9, relative_position_bias_10, permute_14, contiguous_6, relative_position_bias_11, attn_16, attn_17, setitem_14, setitem_15, setitem_16, setitem_17, attn_mask_7, unsqueeze_8, unsqueeze_9, attn_mask_8, eq_1, attn_mask_9, ne_1, masked_fill_2, unsqueeze_10, unsqueeze_11, attn_18, attn_19, attn_20], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_27.run(buf99, buf92, arg53_1, arg52_1, buf95, 4704, 49, stream=raw_stream0)
            del arg52_1
            del arg53_1
            del buf92
            del buf95
            buf100 = reinterpret_tensor(buf91, (16, 6, 49, 32), (9408, 1568, 32, 1), 0); del buf91  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, reshape_14, qkv_7, v_3, matmul_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_20.run(arg56_1, buf89, buf100, 150528, stream=raw_stream0)
            del arg56_1
            del buf89
            buf101 = reinterpret_tensor(buf90, (96, 49, 32), (1568, 32, 1), 0); del buf90  # reuse
            # Topologically Sorted Source Nodes: [qkv_6, reshape_14, qkv_7, attn_15, relative_position_bias_9, relative_position_bias_10, permute_14, contiguous_6, relative_position_bias_11, attn_16, attn_17, setitem_14, setitem_15, setitem_16, setitem_17, attn_mask_7, unsqueeze_8, unsqueeze_9, attn_mask_8, eq_1, attn_mask_9, ne_1, masked_fill_2, unsqueeze_10, unsqueeze_11, attn_18, attn_19, attn_20, matmul_7, v_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten.sub, aten.eq, aten.masked_fill, aten.ne, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf99, (96, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf100, (96, 49, 32), (1568, 32, 1), 0), out=buf101)
            del buf99
            buf102 = reinterpret_tensor(buf100, (16, 49, 6, 32), (9408, 192, 32, 1), 0); del buf100  # reuse
            # Topologically Sorted Source Nodes: [matmul_7, transpose_7, x_43], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_21.run(buf101, buf102, 150528, stream=raw_stream0)
            assert_size_stride(arg55_1, (192, 192), (192, 1), 'input')
            buf103 = reinterpret_tensor(buf101, (784, 192), (192, 1), 0); del buf101  # reuse
            # Topologically Sorted Source Nodes: [matmul_7, transpose_7, x_43, x_44], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf102, (784, 192), (192, 1), 0), reinterpret_tensor(arg55_1, (192, 192), (1, 192), 0), out=buf103)
            del arg55_1
            assert_size_stride_grouped((arg57_1, arg58_1, arg59_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf107 = reinterpret_tensor(buf102, (1, 28, 28, 192), (150528, 5376, 192, 1), 0); del buf102  # reuse
            # Topologically Sorted Source Nodes: [x_44, x_46, permute_18, x_47, x_48, x_50, layer_norm_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_28.run(buf84, arg57_1, buf103, arg58_1, arg59_1, buf107, 784, 192, stream=raw_stream0)
            del arg58_1
            del arg59_1
            assert_size_stride(arg60_1, (768, 192), (192, 1), 'input')
            buf108 = reinterpret_tensor(buf82, (784, 768), (768, 1), 0); del buf82  # reuse
            # Topologically Sorted Source Nodes: [x_44, x_46, permute_18, x_47, x_48, x_50, layer_norm_9, input_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf107, (784, 192), (192, 1), 0), reinterpret_tensor(arg60_1, (192, 768), (1, 192), 0), out=buf108)
            del arg60_1
            assert_size_stride(arg61_1, (768, ), (1, ), 'input')
            buf109 = reinterpret_tensor(buf108, (1, 28, 28, 768), (602112, 21504, 768, 1), 0); del buf108  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_23.run(buf109, arg61_1, 602112, stream=raw_stream0)
            del arg61_1
            assert_size_stride(arg62_1, (192, 768), (768, 1), 'input')
            buf110 = reinterpret_tensor(buf107, (784, 192), (192, 1), 0); del buf107  # reuse
            # Topologically Sorted Source Nodes: [input_19, input_20, input_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf109, (784, 768), (768, 1), 0), reinterpret_tensor(arg62_1, (768, 192), (1, 768), 0), out=buf110)
            del arg62_1
            del buf109
            assert_size_stride(arg63_1, (192, ), (1, ), 'input')
            buf111 = buf84; del buf84  # reuse
            # Topologically Sorted Source Nodes: [x_44, x_46, permute_18, x_47, x_48, x_50, input_22, x_51], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_29.run(buf111, arg57_1, buf103, arg63_1, buf110, 150528, stream=raw_stream0)
            del arg57_1
            del arg63_1
            del buf103
            assert_size_stride_grouped((arg64_1, arg65_1), ((768, ), (768, )), ((1, ), (1, )), 'input')
            buf115 = reinterpret_tensor(buf110, (1, 14, 14, 768), (150528, 10752, 768, 1), 0); del buf110  # reuse
            buf116 = buf115; del buf115  # reuse
            # Topologically Sorted Source Nodes: [x0_1, x1_1, x2_1, x3_1, x_53, x_54], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_cat_native_layer_norm_slice_30.run(buf116, buf111, arg64_1, arg65_1, 196, 768, stream=raw_stream0)
            del arg64_1
            del arg65_1
            del buf111
            assert_size_stride(arg66_1, (384, 768), (768, 1), 'input')
            buf117 = empty_strided_cuda((196, 384), (384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_54, x_55], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf116, (196, 768), (768, 1), 0), reinterpret_tensor(arg66_1, (768, 384), (1, 768), 0), out=buf117)
            del arg66_1
            assert_size_stride_grouped((arg67_1, arg68_1), ((384, ), (384, )), ((1, ), (1, )), 'input')
            buf121 = empty_strided_cuda((1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_55, layer_norm_11, x_57, permute_20, x_58], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_clone_native_layer_norm_permute_view_31.run(buf117, arg67_1, arg68_1, buf121, 196, 384, stream=raw_stream0)
            del arg67_1
            del arg68_1
            assert_size_stride(arg71_1, (1152, 384), (384, 1), 'input')
            buf122 = empty_strided_cuda((196, 1152), (1152, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_55, layer_norm_11, x_57, permute_20, x_58, qkv_8], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf121, (196, 384), (384, 1), 0), reinterpret_tensor(arg71_1, (384, 1152), (1, 384), 0), out=buf122)
            del arg71_1
            assert_size_stride(arg73_1, (1152, ), (1, ), 'input')
            buf123 = reinterpret_tensor(buf121, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf121  # reuse
            # Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, q_8, q_9, attn_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg73_1, buf122, buf123, 75264, stream=raw_stream0)
            buf124 = empty_strided_cuda((4, 12, 32, 49), (18816, 1568, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, k_4, transpose_8, attn_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg73_1, buf122, buf124, 1536, 49, stream=raw_stream0)
            buf125 = empty_strided_cuda((48, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, q_8, q_9, attn_22, k_4, transpose_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf123, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf124, (48, 32, 49), (1568, 49, 1), 0), out=buf125)
            assert_size_stride_grouped((arg70_1, arg69_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf128 = empty_strided_cuda((4, 12, 49, 49), (29184, 2432, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_22, relative_position_bias_12, relative_position_bias_13, permute_19, contiguous_8, relative_position_bias_14, attn_23, attn_24], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34.run(buf125, arg70_1, arg69_1, buf128, 2352, 49, stream=raw_stream0)
            del arg69_1
            del arg70_1
            buf129 = reinterpret_tensor(buf124, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf124  # reuse
            # Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, v_4, matmul_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg73_1, buf122, buf129, 75264, stream=raw_stream0)
            del arg73_1
            buf130 = reinterpret_tensor(buf123, (48, 49, 32), (1568, 32, 1), 0); del buf123  # reuse
            # Topologically Sorted Source Nodes: [qkv_8, reshape_19, qkv_9, attn_22, relative_position_bias_12, relative_position_bias_13, permute_19, contiguous_8, relative_position_bias_14, attn_23, attn_24, matmul_9, v_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf128, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf129, (48, 49, 32), (1568, 32, 1), 0), out=buf130)
            buf131 = reinterpret_tensor(buf129, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf129  # reuse
            # Topologically Sorted Source Nodes: [matmul_9, transpose_9, x_59], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf130, buf131, 75264, stream=raw_stream0)
            assert_size_stride(arg72_1, (384, 384), (384, 1), 'input')
            buf132 = reinterpret_tensor(buf130, (196, 384), (384, 1), 0); del buf130  # reuse
            # Topologically Sorted Source Nodes: [matmul_9, transpose_9, x_59, x_60], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf131, (196, 384), (384, 1), 0), reinterpret_tensor(arg72_1, (384, 384), (1, 384), 0), out=buf132)
            del arg72_1
            assert_size_stride_grouped((arg74_1, arg75_1, arg76_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf136 = reinterpret_tensor(buf131, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf131  # reuse
            # Topologically Sorted Source Nodes: [x_55, x_60, x_62, permute_22, x_63, x_65, layer_norm_12], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37.run(buf117, arg74_1, buf132, arg75_1, arg76_1, buf136, 196, 384, stream=raw_stream0)
            del arg75_1
            del arg76_1
            assert_size_stride(arg77_1, (1536, 384), (384, 1), 'input')
            buf137 = reinterpret_tensor(buf60, (196, 1536), (1536, 1), 0); del buf60  # reuse
            # Topologically Sorted Source Nodes: [x_55, x_60, x_62, permute_22, x_63, x_65, layer_norm_12, input_24], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf136, (196, 384), (384, 1), 0), reinterpret_tensor(arg77_1, (384, 1536), (1, 384), 0), out=buf137)
            del arg77_1
            assert_size_stride(arg78_1, (1536, ), (1, ), 'input')
            buf138 = reinterpret_tensor(buf137, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf137  # reuse
            # Topologically Sorted Source Nodes: [input_24, input_25], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf138, arg78_1, 301056, stream=raw_stream0)
            del arg78_1
            assert_size_stride(arg79_1, (384, 1536), (1536, 1), 'input')
            buf139 = reinterpret_tensor(buf136, (196, 384), (384, 1), 0); del buf136  # reuse
            # Topologically Sorted Source Nodes: [input_24, input_25, input_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf138, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg79_1, (1536, 384), (1, 1536), 0), out=buf139)
            del arg79_1
            assert_size_stride(arg80_1, (384, ), (1, ), 'input')
            buf140 = reinterpret_tensor(buf117, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf117  # reuse
            buf141 = empty_strided_cuda((1, 14, 14, 1), (196, 14, 1, 196), torch.float32)
            buf142 = empty_strided_cuda((1, 14, 14, 1), (196, 14, 1, 196), torch.float32)
            # Topologically Sorted Source Nodes: [x_55, x_60, x_62, permute_22, x_63, x_65, input_27, x_66, layer_norm_13], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39.run(buf140, arg74_1, buf132, arg80_1, buf139, buf141, buf142, 196, 384, stream=raw_stream0)
            del arg74_1
            del arg80_1
            assert_size_stride_grouped((arg81_1, arg82_1), ((384, ), (384, )), ((1, ), (1, )), 'input')
            buf144 = reinterpret_tensor(buf139, (1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), 0); del buf139  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_13, x_68, x_69, permute_24, x_70], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_layer_norm_permute_roll_view_40.run(buf140, buf141, buf142, arg81_1, arg82_1, buf144, 75264, stream=raw_stream0)
            del arg81_1
            del arg82_1
            assert_size_stride(arg85_1, (1152, 384), (384, 1), 'input')
            buf145 = buf122; del buf122  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_13, x_68, x_69, permute_24, x_70, qkv_10], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf144, (196, 384), (384, 1), 0), reinterpret_tensor(arg85_1, (384, 1152), (1, 384), 0), out=buf145)
            del arg85_1
            assert_size_stride(arg87_1, (1152, ), (1, ), 'input')
            buf146 = reinterpret_tensor(buf144, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [qkv_10, reshape_23, qkv_11, q_10, q_11, attn_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg87_1, buf145, buf146, 75264, stream=raw_stream0)
            buf147 = reinterpret_tensor(buf132, (4, 12, 32, 49), (18816, 1568, 49, 1), 0); del buf132  # reuse
            # Topologically Sorted Source Nodes: [qkv_10, reshape_23, qkv_11, k_5, transpose_10, attn_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg87_1, buf145, buf147, 1536, 49, stream=raw_stream0)
            buf148 = buf125; del buf125  # reuse
            # Topologically Sorted Source Nodes: [qkv_10, reshape_23, qkv_11, q_10, q_11, attn_26, k_5, transpose_10], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf146, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf147, (48, 32, 49), (1568, 49, 1), 0), out=buf148)
            buf149 = reinterpret_tensor(buf142, (14, 14), (14, 1), 0); del buf142  # reuse
            buf150 = buf149; del buf149  # reuse
            buf151 = reinterpret_tensor(buf150, (2, 2, 7, 7), (98, 7, 14, 1), 0); del buf150  # reuse
            # Topologically Sorted Source Nodes: [attn_mask_10, setitem_18, setitem_19, setitem_20, setitem_21, setitem_22, setitem_23, setitem_24, setitem_25, setitem_26, attn_mask_12], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_fill_new_zeros_permute_view_41.run(buf151, 196, stream=raw_stream0)
            assert_size_stride_grouped((arg84_1, arg83_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf152 = reinterpret_tensor(buf128, (1, 4, 12, 49, 49), (116736, 29184, 2432, 49, 1), 0); del buf128  # reuse
            buf155 = reinterpret_tensor(buf152, (4, 12, 49, 49), (29184, 2432, 49, 1), 0); del buf152  # reuse
            # Topologically Sorted Source Nodes: [attn_26, relative_position_bias_15, relative_position_bias_16, permute_23, contiguous_10, relative_position_bias_17, attn_27, attn_28, setitem_23, setitem_24, setitem_25, setitem_26, attn_mask_12, unsqueeze_14, unsqueeze_15, attn_mask_13, eq_2, attn_mask_14, ne_2, masked_fill_4, unsqueeze_16, unsqueeze_17, attn_29, attn_30, attn_31], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42.run(buf155, buf148, arg84_1, arg83_1, buf151, 2352, 49, stream=raw_stream0)
            del arg83_1
            del arg84_1
            buf156 = reinterpret_tensor(buf147, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf147  # reuse
            # Topologically Sorted Source Nodes: [qkv_10, reshape_23, qkv_11, v_5, matmul_11], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg87_1, buf145, buf156, 75264, stream=raw_stream0)
            del arg87_1
            buf157 = reinterpret_tensor(buf146, (48, 49, 32), (1568, 32, 1), 0); del buf146  # reuse
            # Topologically Sorted Source Nodes: [qkv_10, reshape_23, qkv_11, attn_26, relative_position_bias_15, relative_position_bias_16, permute_23, contiguous_10, relative_position_bias_17, attn_27, attn_28, setitem_23, setitem_24, setitem_25, setitem_26, attn_mask_12, unsqueeze_14, unsqueeze_15, attn_mask_13, eq_2, attn_mask_14, ne_2, masked_fill_4, unsqueeze_16, unsqueeze_17, attn_29, attn_30, attn_31, matmul_11, v_5], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten.sub, aten.eq, aten.masked_fill, aten.ne, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf155, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf156, (48, 49, 32), (1568, 32, 1), 0), out=buf157)
            buf158 = reinterpret_tensor(buf156, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf156  # reuse
            # Topologically Sorted Source Nodes: [matmul_11, transpose_11, x_71], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf157, buf158, 75264, stream=raw_stream0)
            assert_size_stride(arg86_1, (384, 384), (384, 1), 'input')
            buf159 = reinterpret_tensor(buf157, (196, 384), (384, 1), 0); del buf157  # reuse
            # Topologically Sorted Source Nodes: [matmul_11, transpose_11, x_71, x_72], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf158, (196, 384), (384, 1), 0), reinterpret_tensor(arg86_1, (384, 384), (1, 384), 0), out=buf159)
            del arg86_1
            assert_size_stride_grouped((arg88_1, arg89_1, arg90_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf163 = reinterpret_tensor(buf158, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf158  # reuse
            # Topologically Sorted Source Nodes: [x_72, x_74, permute_27, x_75, x_76, x_78, layer_norm_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43.run(buf140, arg88_1, buf159, arg89_1, arg90_1, buf163, 196, 384, stream=raw_stream0)
            del arg89_1
            del arg90_1
            assert_size_stride(arg91_1, (1536, 384), (384, 1), 'input')
            buf164 = reinterpret_tensor(buf138, (196, 1536), (1536, 1), 0); del buf138  # reuse
            # Topologically Sorted Source Nodes: [x_72, x_74, permute_27, x_75, x_76, x_78, layer_norm_14, input_29], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf163, (196, 384), (384, 1), 0), reinterpret_tensor(arg91_1, (384, 1536), (1, 384), 0), out=buf164)
            del arg91_1
            assert_size_stride(arg92_1, (1536, ), (1, ), 'input')
            buf165 = reinterpret_tensor(buf164, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf164  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf165, arg92_1, 301056, stream=raw_stream0)
            del arg92_1
            assert_size_stride(arg93_1, (384, 1536), (1536, 1), 'input')
            buf166 = reinterpret_tensor(buf163, (196, 384), (384, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [input_29, input_30, input_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf165, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg93_1, (1536, 384), (1, 1536), 0), out=buf166)
            del arg93_1
            assert_size_stride_grouped((arg94_1, arg95_1, arg96_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf167 = buf140; del buf140  # reuse
            buf171 = empty_strided_cuda((1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_72, x_74, permute_27, x_75, x_76, x_78, input_32, x_79, layer_norm_15, x_81, permute_29, x_82], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44.run(buf167, arg88_1, buf159, arg94_1, buf166, arg95_1, arg96_1, buf171, 196, 384, stream=raw_stream0)
            del arg88_1
            del arg94_1
            del arg95_1
            del arg96_1
            assert_size_stride(arg99_1, (1152, 384), (384, 1), 'input')
            buf172 = buf145; del buf145  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_15, x_81, permute_29, x_82, qkv_12], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf171, (196, 384), (384, 1), 0), reinterpret_tensor(arg99_1, (384, 1152), (1, 384), 0), out=buf172)
            del arg99_1
            assert_size_stride(arg101_1, (1152, ), (1, ), 'input')
            buf173 = reinterpret_tensor(buf171, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf171  # reuse
            # Topologically Sorted Source Nodes: [qkv_12, reshape_28, qkv_13, q_12, q_13, attn_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg101_1, buf172, buf173, 75264, stream=raw_stream0)
            buf174 = reinterpret_tensor(buf166, (4, 12, 32, 49), (18816, 1568, 49, 1), 0); del buf166  # reuse
            # Topologically Sorted Source Nodes: [qkv_12, reshape_28, qkv_13, k_6, transpose_12, attn_33], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg101_1, buf172, buf174, 1536, 49, stream=raw_stream0)
            buf175 = buf148; del buf148  # reuse
            # Topologically Sorted Source Nodes: [qkv_12, reshape_28, qkv_13, q_12, q_13, attn_33, k_6, transpose_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf173, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf174, (48, 32, 49), (1568, 49, 1), 0), out=buf175)
            assert_size_stride_grouped((arg98_1, arg97_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf178 = buf155; del buf155  # reuse
            # Topologically Sorted Source Nodes: [attn_33, relative_position_bias_18, relative_position_bias_19, permute_28, contiguous_12, relative_position_bias_20, attn_34, attn_35], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34.run(buf175, arg98_1, arg97_1, buf178, 2352, 49, stream=raw_stream0)
            del arg97_1
            del arg98_1
            buf179 = reinterpret_tensor(buf174, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf174  # reuse
            # Topologically Sorted Source Nodes: [qkv_12, reshape_28, qkv_13, v_6, matmul_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg101_1, buf172, buf179, 75264, stream=raw_stream0)
            del arg101_1
            buf180 = reinterpret_tensor(buf173, (48, 49, 32), (1568, 32, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [qkv_12, reshape_28, qkv_13, attn_33, relative_position_bias_18, relative_position_bias_19, permute_28, contiguous_12, relative_position_bias_20, attn_34, attn_35, matmul_13, v_6], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf178, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf179, (48, 49, 32), (1568, 32, 1), 0), out=buf180)
            buf181 = reinterpret_tensor(buf179, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [matmul_13, transpose_13, x_83], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf180, buf181, 75264, stream=raw_stream0)
            assert_size_stride(arg100_1, (384, 384), (384, 1), 'input')
            buf182 = reinterpret_tensor(buf180, (196, 384), (384, 1), 0); del buf180  # reuse
            # Topologically Sorted Source Nodes: [matmul_13, transpose_13, x_83, x_84], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf181, (196, 384), (384, 1), 0), reinterpret_tensor(arg100_1, (384, 384), (1, 384), 0), out=buf182)
            del arg100_1
            assert_size_stride_grouped((arg102_1, arg103_1, arg104_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf186 = reinterpret_tensor(buf181, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf181  # reuse
            # Topologically Sorted Source Nodes: [x_84, x_86, permute_31, x_87, x_89, layer_norm_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37.run(buf167, arg102_1, buf182, arg103_1, arg104_1, buf186, 196, 384, stream=raw_stream0)
            del arg103_1
            del arg104_1
            assert_size_stride(arg105_1, (1536, 384), (384, 1), 'input')
            buf187 = reinterpret_tensor(buf165, (196, 1536), (1536, 1), 0); del buf165  # reuse
            # Topologically Sorted Source Nodes: [x_84, x_86, permute_31, x_87, x_89, layer_norm_16, input_34], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf186, (196, 384), (384, 1), 0), reinterpret_tensor(arg105_1, (384, 1536), (1, 384), 0), out=buf187)
            del arg105_1
            assert_size_stride(arg106_1, (1536, ), (1, ), 'input')
            buf188 = reinterpret_tensor(buf187, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf187  # reuse
            # Topologically Sorted Source Nodes: [input_34, input_35], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf188, arg106_1, 301056, stream=raw_stream0)
            del arg106_1
            assert_size_stride(arg107_1, (384, 1536), (1536, 1), 'input')
            buf189 = reinterpret_tensor(buf186, (196, 384), (384, 1), 0); del buf186  # reuse
            # Topologically Sorted Source Nodes: [input_34, input_35, input_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf188, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg107_1, (1536, 384), (1, 1536), 0), out=buf189)
            del arg107_1
            assert_size_stride(arg108_1, (384, ), (1, ), 'input')
            buf190 = buf167; del buf167  # reuse
            buf191 = reinterpret_tensor(buf151, (1, 14, 14, 1), (196, 14, 1, 196), 0); del buf151  # reuse
            buf192 = buf141; del buf141  # reuse
            # Topologically Sorted Source Nodes: [x_84, x_86, permute_31, x_87, x_89, input_37, x_90, layer_norm_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39.run(buf190, arg102_1, buf182, arg108_1, buf189, buf191, buf192, 196, 384, stream=raw_stream0)
            del arg102_1
            del arg108_1
            assert_size_stride_grouped((arg109_1, arg110_1), ((384, ), (384, )), ((1, ), (1, )), 'input')
            buf194 = reinterpret_tensor(buf189, (1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), 0); del buf189  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_17, x_92, x_93, permute_33, x_94], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_layer_norm_permute_roll_view_40.run(buf190, buf191, buf192, arg109_1, arg110_1, buf194, 75264, stream=raw_stream0)
            del arg109_1
            del arg110_1
            assert_size_stride(arg113_1, (1152, 384), (384, 1), 'input')
            buf195 = buf172; del buf172  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_17, x_92, x_93, permute_33, x_94, qkv_14], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf194, (196, 384), (384, 1), 0), reinterpret_tensor(arg113_1, (384, 1152), (1, 384), 0), out=buf195)
            del arg113_1
            assert_size_stride(arg115_1, (1152, ), (1, ), 'input')
            buf196 = reinterpret_tensor(buf194, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf194  # reuse
            # Topologically Sorted Source Nodes: [qkv_14, reshape_32, qkv_15, q_14, q_15, attn_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg115_1, buf195, buf196, 75264, stream=raw_stream0)
            buf197 = reinterpret_tensor(buf182, (4, 12, 32, 49), (18816, 1568, 49, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [qkv_14, reshape_32, qkv_15, k_7, transpose_14, attn_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg115_1, buf195, buf197, 1536, 49, stream=raw_stream0)
            buf198 = buf175; del buf175  # reuse
            # Topologically Sorted Source Nodes: [qkv_14, reshape_32, qkv_15, q_14, q_15, attn_37, k_7, transpose_14], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf196, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf197, (48, 32, 49), (1568, 49, 1), 0), out=buf198)
            buf199 = reinterpret_tensor(buf192, (14, 14), (14, 1), 0); del buf192  # reuse
            buf200 = buf199; del buf199  # reuse
            buf201 = reinterpret_tensor(buf200, (2, 2, 7, 7), (98, 7, 14, 1), 0); del buf200  # reuse
            # Topologically Sorted Source Nodes: [attn_mask_15, setitem_27, setitem_28, setitem_29, setitem_30, setitem_31, setitem_32, setitem_33, setitem_34, setitem_35, attn_mask_17], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_fill_new_zeros_permute_view_41.run(buf201, 196, stream=raw_stream0)
            assert_size_stride_grouped((arg112_1, arg111_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf202 = reinterpret_tensor(buf178, (1, 4, 12, 49, 49), (116736, 29184, 2432, 49, 1), 0); del buf178  # reuse
            buf205 = reinterpret_tensor(buf202, (4, 12, 49, 49), (29184, 2432, 49, 1), 0); del buf202  # reuse
            # Topologically Sorted Source Nodes: [attn_37, relative_position_bias_21, relative_position_bias_22, permute_32, contiguous_14, relative_position_bias_23, attn_38, attn_39, setitem_32, setitem_33, setitem_34, setitem_35, attn_mask_17, unsqueeze_20, unsqueeze_21, attn_mask_18, eq_3, attn_mask_19, ne_3, masked_fill_6, unsqueeze_22, unsqueeze_23, attn_40, attn_41, attn_42], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42.run(buf205, buf198, arg112_1, arg111_1, buf201, 2352, 49, stream=raw_stream0)
            del arg111_1
            del arg112_1
            buf206 = reinterpret_tensor(buf197, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf197  # reuse
            # Topologically Sorted Source Nodes: [qkv_14, reshape_32, qkv_15, v_7, matmul_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg115_1, buf195, buf206, 75264, stream=raw_stream0)
            del arg115_1
            buf207 = reinterpret_tensor(buf196, (48, 49, 32), (1568, 32, 1), 0); del buf196  # reuse
            # Topologically Sorted Source Nodes: [qkv_14, reshape_32, qkv_15, attn_37, relative_position_bias_21, relative_position_bias_22, permute_32, contiguous_14, relative_position_bias_23, attn_38, attn_39, setitem_32, setitem_33, setitem_34, setitem_35, attn_mask_17, unsqueeze_20, unsqueeze_21, attn_mask_18, eq_3, attn_mask_19, ne_3, masked_fill_6, unsqueeze_22, unsqueeze_23, attn_40, attn_41, attn_42, matmul_15, v_7], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten.sub, aten.eq, aten.masked_fill, aten.ne, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf205, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf206, (48, 49, 32), (1568, 32, 1), 0), out=buf207)
            buf208 = reinterpret_tensor(buf206, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf206  # reuse
            # Topologically Sorted Source Nodes: [matmul_15, transpose_15, x_95], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf207, buf208, 75264, stream=raw_stream0)
            assert_size_stride(arg114_1, (384, 384), (384, 1), 'input')
            buf209 = reinterpret_tensor(buf207, (196, 384), (384, 1), 0); del buf207  # reuse
            # Topologically Sorted Source Nodes: [matmul_15, transpose_15, x_95, x_96], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf208, (196, 384), (384, 1), 0), reinterpret_tensor(arg114_1, (384, 384), (1, 384), 0), out=buf209)
            del arg114_1
            assert_size_stride_grouped((arg116_1, arg117_1, arg118_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf213 = reinterpret_tensor(buf208, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf208  # reuse
            # Topologically Sorted Source Nodes: [x_96, x_98, permute_36, x_99, x_100, x_102, layer_norm_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43.run(buf190, arg116_1, buf209, arg117_1, arg118_1, buf213, 196, 384, stream=raw_stream0)
            del arg117_1
            del arg118_1
            assert_size_stride(arg119_1, (1536, 384), (384, 1), 'input')
            buf214 = reinterpret_tensor(buf188, (196, 1536), (1536, 1), 0); del buf188  # reuse
            # Topologically Sorted Source Nodes: [x_96, x_98, permute_36, x_99, x_100, x_102, layer_norm_18, input_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf213, (196, 384), (384, 1), 0), reinterpret_tensor(arg119_1, (384, 1536), (1, 384), 0), out=buf214)
            del arg119_1
            assert_size_stride(arg120_1, (1536, ), (1, ), 'input')
            buf215 = reinterpret_tensor(buf214, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf214  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf215, arg120_1, 301056, stream=raw_stream0)
            del arg120_1
            assert_size_stride(arg121_1, (384, 1536), (1536, 1), 'input')
            buf216 = reinterpret_tensor(buf213, (196, 384), (384, 1), 0); del buf213  # reuse
            # Topologically Sorted Source Nodes: [input_39, input_40, input_42], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf215, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg121_1, (1536, 384), (1, 1536), 0), out=buf216)
            del arg121_1
            assert_size_stride_grouped((arg122_1, arg123_1, arg124_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf217 = buf190; del buf190  # reuse
            buf221 = reinterpret_tensor(buf159, (1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), 0); del buf159  # reuse
            # Topologically Sorted Source Nodes: [x_96, x_98, permute_36, x_99, x_100, x_102, input_42, x_103, layer_norm_19, x_105, permute_38, x_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_44.run(buf217, arg116_1, buf209, arg122_1, buf216, arg123_1, arg124_1, buf221, 196, 384, stream=raw_stream0)
            del arg116_1
            del arg122_1
            del arg123_1
            del arg124_1
            del buf209
            assert_size_stride(arg127_1, (1152, 384), (384, 1), 'input')
            buf222 = buf195; del buf195  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_19, x_105, permute_38, x_106, qkv_16], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf221, (196, 384), (384, 1), 0), reinterpret_tensor(arg127_1, (384, 1152), (1, 384), 0), out=buf222)
            del arg127_1
            assert_size_stride(arg129_1, (1152, ), (1, ), 'input')
            buf223 = reinterpret_tensor(buf221, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf221  # reuse
            # Topologically Sorted Source Nodes: [qkv_16, reshape_37, qkv_17, q_16, q_17, attn_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg129_1, buf222, buf223, 75264, stream=raw_stream0)
            buf224 = reinterpret_tensor(buf216, (4, 12, 32, 49), (18816, 1568, 49, 1), 0); del buf216  # reuse
            # Topologically Sorted Source Nodes: [qkv_16, reshape_37, qkv_17, k_8, transpose_16, attn_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg129_1, buf222, buf224, 1536, 49, stream=raw_stream0)
            buf225 = buf198; del buf198  # reuse
            # Topologically Sorted Source Nodes: [qkv_16, reshape_37, qkv_17, q_16, q_17, attn_44, k_8, transpose_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf223, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf224, (48, 32, 49), (1568, 49, 1), 0), out=buf225)
            assert_size_stride_grouped((arg126_1, arg125_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf228 = buf205; del buf205  # reuse
            # Topologically Sorted Source Nodes: [attn_44, relative_position_bias_24, relative_position_bias_25, permute_37, contiguous_16, relative_position_bias_26, attn_45, attn_46], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_34.run(buf225, arg126_1, arg125_1, buf228, 2352, 49, stream=raw_stream0)
            del arg125_1
            del arg126_1
            buf229 = reinterpret_tensor(buf224, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf224  # reuse
            # Topologically Sorted Source Nodes: [qkv_16, reshape_37, qkv_17, v_8, matmul_17], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg129_1, buf222, buf229, 75264, stream=raw_stream0)
            del arg129_1
            buf230 = reinterpret_tensor(buf223, (48, 49, 32), (1568, 32, 1), 0); del buf223  # reuse
            # Topologically Sorted Source Nodes: [qkv_16, reshape_37, qkv_17, attn_44, relative_position_bias_24, relative_position_bias_25, permute_37, contiguous_16, relative_position_bias_26, attn_45, attn_46, matmul_17, v_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf228, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf229, (48, 49, 32), (1568, 32, 1), 0), out=buf230)
            buf231 = reinterpret_tensor(buf229, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf229  # reuse
            # Topologically Sorted Source Nodes: [matmul_17, transpose_17, x_107], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf230, buf231, 75264, stream=raw_stream0)
            assert_size_stride(arg128_1, (384, 384), (384, 1), 'input')
            buf232 = reinterpret_tensor(buf230, (196, 384), (384, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [matmul_17, transpose_17, x_107, x_108], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf231, (196, 384), (384, 1), 0), reinterpret_tensor(arg128_1, (384, 384), (1, 384), 0), out=buf232)
            del arg128_1
            assert_size_stride_grouped((arg130_1, arg131_1, arg132_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf236 = reinterpret_tensor(buf231, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf231  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_110, permute_40, x_111, x_113, layer_norm_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_37.run(buf217, arg130_1, buf232, arg131_1, arg132_1, buf236, 196, 384, stream=raw_stream0)
            del arg131_1
            del arg132_1
            assert_size_stride(arg133_1, (1536, 384), (384, 1), 'input')
            buf237 = reinterpret_tensor(buf215, (196, 1536), (1536, 1), 0); del buf215  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_110, permute_40, x_111, x_113, layer_norm_20, input_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf236, (196, 384), (384, 1), 0), reinterpret_tensor(arg133_1, (384, 1536), (1, 384), 0), out=buf237)
            del arg133_1
            assert_size_stride(arg134_1, (1536, ), (1, ), 'input')
            buf238 = reinterpret_tensor(buf237, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf237  # reuse
            # Topologically Sorted Source Nodes: [input_44, input_45], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf238, arg134_1, 301056, stream=raw_stream0)
            del arg134_1
            assert_size_stride(arg135_1, (384, 1536), (1536, 1), 'input')
            buf239 = reinterpret_tensor(buf236, (196, 384), (384, 1), 0); del buf236  # reuse
            # Topologically Sorted Source Nodes: [input_44, input_45, input_47], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf238, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg135_1, (1536, 384), (1, 1536), 0), out=buf239)
            del arg135_1
            assert_size_stride(arg136_1, (384, ), (1, ), 'input')
            buf240 = buf217; del buf217  # reuse
            buf241 = reinterpret_tensor(buf201, (1, 14, 14, 1), (196, 14, 1, 196), 0); del buf201  # reuse
            buf242 = buf191; del buf191  # reuse
            # Topologically Sorted Source Nodes: [x_108, x_110, permute_40, x_111, x_113, input_47, x_114, layer_norm_21], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_view_39.run(buf240, arg130_1, buf232, arg136_1, buf239, buf241, buf242, 196, 384, stream=raw_stream0)
            del arg130_1
            del arg136_1
            assert_size_stride_grouped((arg137_1, arg138_1), ((384, ), (384, )), ((1, ), (1, )), 'input')
            buf244 = reinterpret_tensor(buf239, (1, 2, 2, 7, 7, 384), (75264, 37632, 18816, 2688, 384, 1), 0); del buf239  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_21, x_116, x_117, permute_42, x_118], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_native_layer_norm_permute_roll_view_40.run(buf240, buf241, buf242, arg137_1, arg138_1, buf244, 75264, stream=raw_stream0)
            del arg137_1
            del arg138_1
            del buf241
            assert_size_stride(arg141_1, (1152, 384), (384, 1), 'input')
            buf245 = buf222; del buf222  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_21, x_116, x_117, permute_42, x_118, qkv_18], Original ATen: [aten.native_layer_norm, aten.roll, aten.view, aten.permute, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf244, (196, 384), (384, 1), 0), reinterpret_tensor(arg141_1, (384, 1152), (1, 384), 0), out=buf245)
            del arg141_1
            assert_size_stride(arg143_1, (1152, ), (1, ), 'input')
            buf246 = reinterpret_tensor(buf244, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf244  # reuse
            # Topologically Sorted Source Nodes: [qkv_18, reshape_41, qkv_19, q_18, q_19, attn_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_mul_permute_select_view_32.run(arg143_1, buf245, buf246, 75264, stream=raw_stream0)
            buf247 = reinterpret_tensor(buf232, (4, 12, 32, 49), (18816, 1568, 49, 1), 0); del buf232  # reuse
            # Topologically Sorted Source Nodes: [qkv_18, reshape_41, qkv_19, k_9, transpose_18, attn_48], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_transpose_view_33.run(arg143_1, buf245, buf247, 1536, 49, stream=raw_stream0)
            buf248 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [qkv_18, reshape_41, qkv_19, q_18, q_19, attn_48, k_9, transpose_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.clone, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf246, (48, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf247, (48, 32, 49), (1568, 49, 1), 0), out=buf248)
            buf249 = reinterpret_tensor(buf242, (14, 14), (14, 1), 0); del buf242  # reuse
            buf250 = buf249; del buf249  # reuse
            buf251 = reinterpret_tensor(buf250, (2, 2, 7, 7), (98, 7, 14, 1), 0); del buf250  # reuse
            # Topologically Sorted Source Nodes: [attn_mask_20, setitem_36, setitem_37, setitem_38, setitem_39, setitem_40, setitem_41, setitem_42, setitem_43, setitem_44, attn_mask_22], Original ATen: [aten.new_zeros, aten.fill, aten.view, aten.permute, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_fill_new_zeros_permute_view_41.run(buf251, 196, stream=raw_stream0)
            assert_size_stride_grouped((arg140_1, arg139_1), ((2401, ), (169, 12)), ((1, ), (12, 1)), 'input')
            buf252 = reinterpret_tensor(buf228, (1, 4, 12, 49, 49), (116736, 29184, 2432, 49, 1), 0); del buf228  # reuse
            buf255 = reinterpret_tensor(buf252, (4, 12, 49, 49), (29184, 2432, 49, 1), 0); del buf252  # reuse
            # Topologically Sorted Source Nodes: [attn_48, relative_position_bias_27, relative_position_bias_28, permute_41, contiguous_18, relative_position_bias_29, attn_49, attn_50, setitem_41, setitem_42, setitem_43, setitem_44, attn_mask_22, unsqueeze_26, unsqueeze_27, attn_mask_23, eq_4, attn_mask_24, ne_4, masked_fill_8, unsqueeze_28, unsqueeze_29, attn_51, attn_52, attn_53], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten._unsafe_view, aten.sub, aten.eq, aten.masked_fill, aten.ne, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax__unsafe_view_add_clone_eq_fill_index_masked_fill_ne_permute_prepare_softmax_online_sub_unsqueeze_view_42.run(buf255, buf248, arg140_1, arg139_1, buf251, 2352, 49, stream=raw_stream0)
            del arg139_1
            del arg140_1
            del buf248
            del buf251
            buf256 = reinterpret_tensor(buf247, (4, 12, 49, 32), (18816, 1568, 32, 1), 0); del buf247  # reuse
            # Topologically Sorted Source Nodes: [qkv_18, reshape_41, qkv_19, v_9, matmul_19], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.select, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_clone_permute_select_view_35.run(arg143_1, buf245, buf256, 75264, stream=raw_stream0)
            del arg143_1
            del buf245
            buf257 = reinterpret_tensor(buf246, (48, 49, 32), (1568, 32, 1), 0); del buf246  # reuse
            # Topologically Sorted Source Nodes: [qkv_18, reshape_41, qkv_19, attn_48, relative_position_bias_27, relative_position_bias_28, permute_41, contiguous_18, relative_position_bias_29, attn_49, attn_50, setitem_41, setitem_42, setitem_43, setitem_44, attn_mask_22, unsqueeze_26, unsqueeze_27, attn_mask_23, eq_4, attn_mask_24, ne_4, masked_fill_8, unsqueeze_28, unsqueeze_29, attn_51, attn_52, attn_53, matmul_19, v_9], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten.fill, aten.sub, aten.eq, aten.masked_fill, aten.ne, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf255, (48, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf256, (48, 49, 32), (1568, 32, 1), 0), out=buf257)
            del buf255
            buf258 = reinterpret_tensor(buf256, (4, 49, 12, 32), (18816, 384, 32, 1), 0); del buf256  # reuse
            # Topologically Sorted Source Nodes: [matmul_19, transpose_19, x_119], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_36.run(buf257, buf258, 75264, stream=raw_stream0)
            assert_size_stride(arg142_1, (384, 384), (384, 1), 'input')
            buf259 = reinterpret_tensor(buf257, (196, 384), (384, 1), 0); del buf257  # reuse
            # Topologically Sorted Source Nodes: [matmul_19, transpose_19, x_119, x_120], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf258, (196, 384), (384, 1), 0), reinterpret_tensor(arg142_1, (384, 384), (1, 384), 0), out=buf259)
            del arg142_1
            assert_size_stride_grouped((arg144_1, arg145_1, arg146_1), ((384, ), (384, ), (384, )), ((1, ), (1, ), (1, )), 'input')
            buf263 = reinterpret_tensor(buf258, (1, 14, 14, 384), (75264, 5376, 384, 1), 0); del buf258  # reuse
            # Topologically Sorted Source Nodes: [x_120, x_122, permute_45, x_123, x_124, x_126, layer_norm_22], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_clone_native_layer_norm_permute_roll_view_43.run(buf240, arg144_1, buf259, arg145_1, arg146_1, buf263, 196, 384, stream=raw_stream0)
            del arg145_1
            del arg146_1
            assert_size_stride(arg147_1, (1536, 384), (384, 1), 'input')
            buf264 = reinterpret_tensor(buf238, (196, 1536), (1536, 1), 0); del buf238  # reuse
            # Topologically Sorted Source Nodes: [x_120, x_122, permute_45, x_123, x_124, x_126, layer_norm_22, input_49], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf263, (196, 384), (384, 1), 0), reinterpret_tensor(arg147_1, (384, 1536), (1, 384), 0), out=buf264)
            del arg147_1
            assert_size_stride(arg148_1, (1536, ), (1, ), 'input')
            buf265 = reinterpret_tensor(buf264, (1, 14, 14, 1536), (301056, 21504, 1536, 1), 0); del buf264  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_38.run(buf265, arg148_1, 301056, stream=raw_stream0)
            del arg148_1
            assert_size_stride(arg149_1, (384, 1536), (1536, 1), 'input')
            buf266 = reinterpret_tensor(buf263, (196, 384), (384, 1), 0); del buf263  # reuse
            # Topologically Sorted Source Nodes: [input_49, input_50, input_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf265, (196, 1536), (1536, 1), 0), reinterpret_tensor(arg149_1, (1536, 384), (1, 1536), 0), out=buf266)
            del arg149_1
            del buf265
            assert_size_stride(arg150_1, (384, ), (1, ), 'input')
            buf267 = buf240; del buf240  # reuse
            # Topologically Sorted Source Nodes: [x_120, x_122, permute_45, x_123, x_124, x_126, input_52, x_127], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.clone, aten.roll, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_addmm_clone_permute_roll_view_45.run(buf267, arg144_1, buf259, arg150_1, buf266, 75264, stream=raw_stream0)
            del arg144_1
            del arg150_1
            del buf259
            assert_size_stride_grouped((arg151_1, arg152_1), ((1536, ), (1536, )), ((1, ), (1, )), 'input')
            buf271 = reinterpret_tensor(buf266, (1, 7, 7, 1536), (75264, 10752, 1536, 1), 0); del buf266  # reuse
            buf272 = buf271; del buf271  # reuse
            # Topologically Sorted Source Nodes: [x0_2, x1_2, x2_2, x3_2, x_129, x_130], Original ATen: [aten.slice, aten.cat, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_cat_native_layer_norm_slice_46.run(buf272, buf267, arg151_1, arg152_1, 49, 1536, stream=raw_stream0)
            del arg151_1
            del arg152_1
            del buf267
            assert_size_stride(arg153_1, (768, 1536), (1536, 1), 'input')
            buf273 = empty_strided_cuda((49, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_130, x_131], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf272, (49, 1536), (1536, 1), 0), reinterpret_tensor(arg153_1, (1536, 768), (1, 1536), 0), out=buf273)
            del arg153_1
            del buf272
            assert_size_stride_grouped((arg154_1, arg155_1), ((768, ), (768, )), ((1, ), (1, )), 'input')
            buf277 = empty_strided_cuda((1, 7, 7, 768), (37632, 5376, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_131, layer_norm_24], Original ATen: [aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_native_layer_norm_47.run(buf273, arg154_1, arg155_1, buf277, 49, 768, stream=raw_stream0)
            del arg154_1
            del arg155_1
            assert_size_stride_grouped((arg160_1, arg158_1), ((2304, ), (2304, 768)), ((1, ), (768, 1)), 'input')
            buf278 = empty_strided_cuda((49, 2304), (2304, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_131, layer_norm_24, x_133, permute_47, x_134, qkv_20], Original ATen: [aten._unsafe_view, aten.native_layer_norm, aten.view, aten.permute, aten.t, aten.addmm]
            extern_kernels.addmm(arg160_1, reinterpret_tensor(buf277, (49, 768), (768, 1), 0), reinterpret_tensor(arg158_1, (768, 2304), (1, 768), 0), alpha=1, beta=1, out=buf278)
            del arg158_1
            del arg160_1
            buf279 = reinterpret_tensor(buf277, (1, 24, 49, 32), (37632, 1568, 32, 1), 0); del buf277  # reuse
            # Topologically Sorted Source Nodes: [qkv_20, reshape_46, qkv_21, q_20, q_21], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_48.run(buf278, buf279, 37632, stream=raw_stream0)
            buf280 = empty_strided_cuda((24, 49, 49), (2401, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [qkv_20, reshape_46, qkv_21, q_20, q_21, attn_55, k_10, transpose_20], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf279, (24, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf278, (24, 32, 49), (32, 1, 2304), 768), out=buf280)
            assert_size_stride_grouped((arg157_1, arg156_1), ((2401, ), (169, 24)), ((1, ), (24, 1)), 'input')
            buf283 = empty_strided_cuda((1, 24, 49, 49), (58368, 2432, 49, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attn_55, relative_position_bias_30, relative_position_bias_31, permute_46, contiguous_20, relative_position_bias_32, attn_56, attn_57], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49.run(buf280, arg157_1, arg156_1, buf283, 1176, 49, stream=raw_stream0)
            del arg156_1
            del arg157_1
            buf284 = reinterpret_tensor(buf279, (24, 49, 32), (1568, 32, 1), 0); del buf279  # reuse
            # Topologically Sorted Source Nodes: [qkv_20, reshape_46, qkv_21, attn_55, relative_position_bias_30, relative_position_bias_31, permute_46, contiguous_20, relative_position_bias_32, attn_56, attn_57, matmul_21, v_10], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf283, (24, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf278, (24, 49, 32), (32, 2304, 1), 1536), out=buf284)
            buf285 = empty_strided_cuda((1, 49, 24, 32), (37632, 768, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_21, transpose_21, x_135], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_50.run(buf284, buf285, 37632, stream=raw_stream0)
            assert_size_stride(arg159_1, (768, 768), (768, 1), 'input')
            buf286 = reinterpret_tensor(buf284, (49, 768), (768, 1), 0); del buf284  # reuse
            # Topologically Sorted Source Nodes: [matmul_21, transpose_21, x_135, x_136], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf285, (49, 768), (768, 1), 0), reinterpret_tensor(arg159_1, (768, 768), (1, 768), 0), out=buf286)
            del arg159_1
            assert_size_stride_grouped((arg161_1, arg162_1, arg163_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf290 = reinterpret_tensor(buf285, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf285  # reuse
            # Topologically Sorted Source Nodes: [x_131, x_136, x_138, permute_49, x_139, x_141, layer_norm_25], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51.run(buf273, arg161_1, buf286, arg162_1, arg163_1, buf290, 49, 768, stream=raw_stream0)
            del arg162_1
            del arg163_1
            assert_size_stride(arg164_1, (3072, 768), (768, 1), 'input')
            buf291 = reinterpret_tensor(buf116, (49, 3072), (3072, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [x_131, x_136, x_138, permute_49, x_139, x_141, layer_norm_25, input_54], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf290, (49, 768), (768, 1), 0), reinterpret_tensor(arg164_1, (768, 3072), (1, 768), 0), out=buf291)
            del arg164_1
            assert_size_stride(arg165_1, (3072, ), (1, ), 'input')
            buf292 = reinterpret_tensor(buf291, (1, 7, 7, 3072), (150528, 21504, 3072, 1), 0); del buf291  # reuse
            # Topologically Sorted Source Nodes: [input_54, input_55], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_52.run(buf292, arg165_1, 150528, stream=raw_stream0)
            del arg165_1
            assert_size_stride(arg166_1, (768, 3072), (3072, 1), 'input')
            buf293 = reinterpret_tensor(buf290, (49, 768), (768, 1), 0); del buf290  # reuse
            # Topologically Sorted Source Nodes: [input_54, input_55, input_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf292, (49, 3072), (3072, 1), 0), reinterpret_tensor(arg166_1, (3072, 768), (1, 3072), 0), out=buf293)
            del arg166_1
            assert_size_stride_grouped((arg167_1, arg168_1, arg169_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf294 = reinterpret_tensor(buf273, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf273  # reuse
            buf298 = empty_strided_cuda((1, 7, 7, 768), (37632, 5376, 768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_131, x_136, x_138, permute_49, x_139, x_141, input_57, x_142, layer_norm_26], Original ATen: [aten._unsafe_view, aten.addmm, aten.view, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_53.run(buf294, arg161_1, buf286, arg167_1, buf293, arg168_1, arg169_1, buf298, 49, 768, stream=raw_stream0)
            del arg161_1
            del arg167_1
            del arg168_1
            del arg169_1
            del buf286
            assert_size_stride_grouped((arg174_1, arg172_1), ((2304, ), (2304, 768)), ((1, ), (768, 1)), 'input')
            buf299 = buf278; del buf278  # reuse
            # Topologically Sorted Source Nodes: [layer_norm_26, x_144, permute_51, x_145, qkv_22], Original ATen: [aten.native_layer_norm, aten.view, aten.permute, aten.t, aten.addmm]
            extern_kernels.addmm(arg174_1, reinterpret_tensor(buf298, (49, 768), (768, 1), 0), reinterpret_tensor(arg172_1, (768, 2304), (1, 768), 0), alpha=1, beta=1, out=buf299)
            del arg172_1
            del arg174_1
            buf300 = reinterpret_tensor(buf298, (1, 24, 49, 32), (37632, 1568, 32, 1), 0); del buf298  # reuse
            # Topologically Sorted Source Nodes: [qkv_22, reshape_50, qkv_23, q_22, q_23], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_permute_select_view_48.run(buf299, buf300, 37632, stream=raw_stream0)
            buf301 = buf280; del buf280  # reuse
            # Topologically Sorted Source Nodes: [qkv_22, reshape_50, qkv_23, q_22, q_23, attn_59, k_11, transpose_22], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.select, aten.mul, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf300, (24, 49, 32), (1568, 32, 1), 0), reinterpret_tensor(buf299, (24, 32, 49), (32, 1, 2304), 768), out=buf301)
            assert_size_stride_grouped((arg171_1, arg170_1), ((2401, ), (169, 24)), ((1, ), (24, 1)), 'input')
            buf304 = buf283; del buf283  # reuse
            # Topologically Sorted Source Nodes: [attn_59, relative_position_bias_33, relative_position_bias_34, permute_50, contiguous_22, relative_position_bias_35, attn_60, attn_61], Original ATen: [aten.view, aten.index, aten.permute, aten.clone, aten.unsqueeze, aten.add, prims.prepare_softmax_online, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_add_clone_index_permute_prepare_softmax_online_unsqueeze_view_49.run(buf301, arg171_1, arg170_1, buf304, 1176, 49, stream=raw_stream0)
            del arg170_1
            del arg171_1
            del buf301
            buf305 = reinterpret_tensor(buf300, (24, 49, 32), (1568, 32, 1), 0); del buf300  # reuse
            # Topologically Sorted Source Nodes: [qkv_22, reshape_50, qkv_23, attn_59, relative_position_bias_33, relative_position_bias_34, permute_50, contiguous_22, relative_position_bias_35, attn_60, attn_61, matmul_23, v_11], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.index, aten.clone, aten.unsqueeze, aten.add, aten._softmax, aten.select, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf304, (24, 49, 49), (2432, 49, 1), 0), reinterpret_tensor(buf299, (24, 49, 32), (32, 2304, 1), 1536), out=buf305)
            del buf299
            del buf304
            buf306 = reinterpret_tensor(buf293, (1, 49, 24, 32), (37632, 768, 32, 1), 0); del buf293  # reuse
            # Topologically Sorted Source Nodes: [matmul_23, transpose_23, x_146], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_50.run(buf305, buf306, 37632, stream=raw_stream0)
            assert_size_stride(arg173_1, (768, 768), (768, 1), 'input')
            buf307 = reinterpret_tensor(buf305, (49, 768), (768, 1), 0); del buf305  # reuse
            # Topologically Sorted Source Nodes: [matmul_23, transpose_23, x_146, x_147], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf306, (49, 768), (768, 1), 0), reinterpret_tensor(arg173_1, (768, 768), (1, 768), 0), out=buf307)
            del arg173_1
            assert_size_stride_grouped((arg175_1, arg176_1, arg177_1), ((768, ), (768, ), (768, )), ((1, ), (1, ), (1, )), 'input')
            buf311 = reinterpret_tensor(buf306, (1, 7, 7, 768), (37632, 5376, 768, 1), 0); del buf306  # reuse
            # Topologically Sorted Source Nodes: [x_147, x_149, permute_53, x_150, x_152, layer_norm_27], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_51.run(buf294, arg175_1, buf307, arg176_1, arg177_1, buf311, 49, 768, stream=raw_stream0)
            del arg176_1
            del arg177_1
            assert_size_stride(arg178_1, (3072, 768), (768, 1), 'input')
            buf312 = reinterpret_tensor(buf292, (49, 3072), (3072, 1), 0); del buf292  # reuse
            # Topologically Sorted Source Nodes: [x_147, x_149, permute_53, x_150, x_152, layer_norm_27, input_59], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.add, aten.native_layer_norm, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf311, (49, 768), (768, 1), 0), reinterpret_tensor(arg178_1, (768, 3072), (1, 768), 0), out=buf312)
            del arg178_1
            assert_size_stride(arg179_1, (3072, ), (1, ), 'input')
            buf313 = reinterpret_tensor(buf312, (1, 7, 7, 3072), (150528, 21504, 3072, 1), 0); del buf312  # reuse
            # Topologically Sorted Source Nodes: [input_59, input_60], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_52.run(buf313, arg179_1, 150528, stream=raw_stream0)
            del arg179_1
            assert_size_stride(arg180_1, (768, 3072), (3072, 1), 'input')
            buf314 = reinterpret_tensor(buf311, (49, 768), (768, 1), 0); del buf311  # reuse
            # Topologically Sorted Source Nodes: [input_59, input_60, input_62], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf313, (49, 3072), (3072, 1), 0), reinterpret_tensor(arg180_1, (3072, 768), (1, 3072), 0), out=buf314)
            del arg180_1
            del buf313
            assert_size_stride(arg181_1, (768, ), (1, ), 'input')
            buf315 = buf294; del buf294  # reuse
            buf316 = empty_strided_cuda((1, 7, 7, 1), (49, 7, 1, 49), torch.float32)
            buf317 = empty_strided_cuda((1, 7, 7, 1), (49, 7, 1, 49), torch.float32)
            # Topologically Sorted Source Nodes: [x_147, x_149, permute_53, x_150, x_152, input_62, x_153, x_154], Original ATen: [aten.addmm, aten._unsafe_view, aten.view, aten.permute, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_permute_view_54.run(buf315, arg175_1, buf307, arg181_1, buf314, buf316, buf317, 49, 768, stream=raw_stream0)
            del arg175_1
            del arg181_1
            del buf307
            del buf314
            assert_size_stride_grouped((arg182_1, arg183_1), ((768, ), (768, )), ((1, ), (1, )), 'input')
            buf319 = empty_strided_cuda((1, 768, 1, 1), (768, 1, 768, 768), torch.float32)
            buf320 = reinterpret_tensor(buf319, (1, 768, 1, 1), (768, 1, 1, 1), 0); del buf319  # reuse
            # Topologically Sorted Source Nodes: [x_154, x_155, x_156], Original ATen: [aten.native_layer_norm, aten.permute, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_mean_native_layer_norm_permute_55.run(buf320, buf315, buf316, buf317, arg182_1, arg183_1, 768, 49, stream=raw_stream0)
            del arg182_1
            del arg183_1
            del buf315
            del buf316
            del buf317
            assert_size_stride_grouped((arg185_1, arg184_1), ((1000, ), (1000, 768)), ((1, ), (768, 1)), 'input')
            buf321 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_156, x_157, x_158], Original ATen: [aten.as_strided, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg185_1, reinterpret_tensor(buf320, (1, 768), (768, 1), 0), reinterpret_tensor(arg184_1, (768, 1000), (1, 768), 0), alpha=1, beta=1, out=buf321)
            del arg184_1
            del arg185_1
            del buf320
        return (buf321, )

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
    arg5_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((169, 3), (3, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg9_1 = rand_strided((288, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((96, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((384, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((96, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((169, 3), (3, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg23_1 = rand_strided((288, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((96, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((384, 96), (96, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((96, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((96, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((192, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((169, 6), (6, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg40_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((169, 6), (6, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg54_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((384, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg71_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg85_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg99_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg113_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg127_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((169, 12), (12, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg141_1 = rand_strided((1152, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((384, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((1152, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((1536, 384), (384, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((384, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((384, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((1536, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg153_1 = rand_strided((768, 1536), (1536, 1), device='cuda:0', dtype=torch.float32)
    arg154_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg155_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg156_1 = rand_strided((169, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg157_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg158_1 = rand_strided((2304, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg159_1 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg160_1 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg161_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg162_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg163_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg164_1 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg165_1 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg166_1 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    arg167_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg168_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg169_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg170_1 = rand_strided((169, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg171_1 = rand_strided((2401, ), (1, ), device='cuda:0', dtype=torch.int64)
    arg172_1 = rand_strided((2304, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg173_1 = rand_strided((768, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg174_1 = rand_strided((2304, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg175_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg176_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg177_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg178_1 = rand_strided((3072, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg179_1 = rand_strided((3072, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg180_1 = rand_strided((768, 3072), (3072, 1), device='cuda:0', dtype=torch.float32)
    arg181_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg182_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg183_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg184_1 = rand_strided((1000, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg185_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1, arg153_1, arg154_1, arg155_1, arg156_1, arg157_1, arg158_1, arg159_1, arg160_1, arg161_1, arg162_1, arg163_1, arg164_1, arg165_1, arg166_1, arg167_1, arg168_1, arg169_1, arg170_1, arg171_1, arg172_1, arg173_1, arg174_1, arg175_1, arg176_1, arg177_1, arg178_1, arg179_1, arg180_1, arg181_1, arg182_1, arg183_1, arg184_1, arg185_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

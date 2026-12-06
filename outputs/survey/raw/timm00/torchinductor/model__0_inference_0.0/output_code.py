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


# kernel path: /workspace/work/survey/cache/ix/cixdmeog4xndqfw77ae42caaf2wtnzbmzceljr7iecivqpm6smj6.py
# Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   expand => expand
#   flatten => view
#   x => convolution
#   x_1 => permute
#   x_2 => cat
#   x_3 => add
#   x_5 => var_mean
# Graph fragment:
#   %arg3_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %expand : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg3_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %add : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %arg4_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add, [2]), kwargs = {correction: 0, keepdim: True})
#   return %buf1,%buf2,%buf3
triton_red_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_0 = async_compile.triton('triton_red_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr', 'R0_BLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_red_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 3, 'num_reduction': 3, 'autotune_hints': (), 'tiling_scores': {'x': 9456, 'r0_': 152832}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_red_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_0(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr, R0_BLOCK : tl.constexpr):
    xnumel = 394
    r0_numel = 96
    rnumel = r0_numel
    RBLOCK: tl.constexpr = R0_BLOCK
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:, None]
    xmask = xindex < xnumel
    r0_base = tl.arange(0, R0_BLOCK)[None, :]
    rbase = r0_base
    x1 = xindex // 2
    x0 = (xindex % 2)
    x3 = xindex
    tmp20_mean = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp20_m2 = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    tmp20_weight = tl.zeros([XBLOCK, R0_BLOCK], tl.float32)
    for r0_offset in tl.range(0, r0_numel, R0_BLOCK):
        r0_index = r0_offset + r0_base
        r0_mask = r0_index < r0_numel
        roffset = r0_offset
        rindex = r0_index
        r0_2 = r0_index
        tmp17 = tl.load(in_ptr3 + (r0_2 + 96*x3), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
        tmp0 = (x1).to(tl.int32)
        tmp1 = tl.full([1, 1], 0, tl.int64)
        tmp2 = tmp0 >= tmp1
        tmp3 = (x1).to(tl.int64)
        tmp4 = (tmp3).to(tl.int64)
        tmp5 = tl.full([1, 1], 1, tl.int64)
        tmp6 = tmp4 < tmp5
        tmp7 = tl.load(in_ptr0 + (r0_2 + 96*x0), r0_mask & tmp6 & xmask, eviction_policy='evict_last', other=0.0)
        tmp8 = tmp0 >= tmp5
        tmp9 = tl.full([1, 1], 197, tl.int64)
        tmp10 = tmp0 < tmp9
        tmp11 = tl.load(in_ptr1 + (196*r0_2 + 18816*x0 + ((((-1) + x1) % 196))), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp12 = tl.load(in_ptr2 + (r0_2 + 96*x0), r0_mask & tmp8 & xmask, eviction_policy='evict_last', other=0.0)
        tmp13 = tmp11 + tmp12
        tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
        tmp15 = tl.where(tmp8, tmp13, tmp14)
        tmp16 = tl.where(tmp6, tmp7, tmp15)
        tmp18 = tmp16 + tmp17
        tmp19 = tl.broadcast_to(tmp18, [XBLOCK, R0_BLOCK])
        tmp20_mean_next, tmp20_m2_next, tmp20_weight_next = triton_helpers.welford_reduce(
            tmp19, tmp20_mean, tmp20_m2, tmp20_weight, roffset == 0
        )
        tmp20_mean = tl.where(r0_mask & xmask, tmp20_mean_next, tmp20_mean)
        tmp20_m2 = tl.where(r0_mask & xmask, tmp20_m2_next, tmp20_m2)
        tmp20_weight = tl.where(r0_mask & xmask, tmp20_weight_next, tmp20_weight)
    tmp21, tmp22, tmp23 = triton_helpers.welford(tmp20_mean, tmp20_m2, tmp20_weight, 1)
    tmp20 = tmp21[:, None]
    tmp24 = tmp22[:, None]
    tmp25 = tmp23[:, None]
    tl.store(out_ptr0 + (x3), tmp20, xmask)
    tl.store(out_ptr1 + (x3), tmp24, xmask)
    tl.store(out_ptr2 + (x3), tmp25, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/uw/cuw5lfuptnqrmmxnpicobh75w3tqgnblnhfgvxhrfha5fwbvbupr.py
# Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   expand => expand
#   flatten => view
#   x => convolution
#   x_1 => permute
#   x_2 => cat
#   x_3 => add
#   x_5 => var_mean
# Graph fragment:
#   %buf1 : Tensor "f32[1, 197, 1, 2][394, 2, 394, 1]cuda:0" = PlaceHolder[target=buf1]
#   %buf2 : Tensor "f32[1, 197, 1, 2][394, 2, 394, 1]cuda:0" = PlaceHolder[target=buf2]
#   %buf3 : Tensor "f32[1, 197, 1, 2][394, 2, 394, 1]cuda:0" = PlaceHolder[target=buf3]
#   %expand : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg3_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %add : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %arg4_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add, [2]), kwargs = {correction: 0, keepdim: True})
#   return %getitem_1,%buf5
triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_1 = async_compile.triton('triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 256, 'r0_': 2},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 2, 'num_reduction': 2, 'autotune_hints': (), 'tiling_scores': {'x': 3152, 'r0_': 1182}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_1(in_ptr0, in_ptr1, in_ptr2, out_ptr0, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    tmp2 = tl.load(in_ptr2 + (r0_1 + 2*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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


# kernel path: /workspace/work/survey/cache/42/c42uny5awvi3zwld735konastu5k4yoco5yomrdvk4tmjj4yfzpp.py
# Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   expand => expand
#   flatten => view
#   x => convolution
#   x_1 => permute
#   x_2 => cat
#   x_3 => add
#   x_5 => add_1, add_2, mul, mul_1, rsqrt, sub, var_mean
# Graph fragment:
#   %arg3_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %getitem_1 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf5 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf5]
#   %arg5_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg5_1]
#   %mul_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=mul_1]
#   %arg6_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg6_1]
#   %expand : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg3_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %add : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %arg4_1), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add, %getitem_1), kwargs = {})
#   %add_1 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-06), kwargs = {})
#   %rsqrt : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_1,), kwargs = {})
#   %mul : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg5_1), kwargs = {})
#   %add_2 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %arg6_1), kwargs = {})
#   return %mul_1,%add_2
triton_poi_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2 = async_compile.triton('triton_poi_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 65536}, 
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'in_ptr7': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 458536}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, xnumel, XBLOCK : tl.constexpr):
    xnumel = 37824
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = xindex // 192
    x0 = (xindex % 192)
    x2 = xindex
    tmp17 = tl.load(in_ptr3 + (x2), xmask)
    tmp19 = tl.load(in_ptr4 + (x1), xmask, eviction_policy='evict_last')
    tmp21 = tl.load(in_ptr5 + (x1), xmask, eviction_policy='evict_last')
    tmp28 = tl.load(in_ptr6 + (x0), xmask, eviction_policy='evict_last')
    tmp30 = tl.load(in_ptr7 + (x0), xmask, eviction_policy='evict_last')
    tmp0 = (x1).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x1).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (x0), tmp6 & xmask, eviction_policy='evict_last', other=0.0)
    tmp8 = tmp0 >= tmp5
    tmp9 = tl.full([1], 197, tl.int64)
    tmp10 = tmp0 < tmp9
    tmp11 = tl.load(in_ptr1 + (196*x0 + ((((-1) + x1) % 196))), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp12 = tl.load(in_ptr2 + (x0), tmp8 & xmask, eviction_policy='evict_last', other=0.0)
    tmp13 = tmp11 + tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp8, tmp13, tmp14)
    tmp16 = tl.where(tmp6, tmp7, tmp15)
    tmp18 = tmp16 + tmp17
    tmp20 = tmp18 - tmp19
    tmp22 = tl.full([1], 192.0, tl.float32)
    tmp23 = (tmp21 / tmp22)
    tmp24 = tl.full([1], 1e-06, tl.float32)
    tmp25 = tmp23 + tmp24
    tmp26 = libdevice.rsqrt(tmp25)
    tmp27 = tmp20 * tmp26
    tmp29 = tmp27 * tmp28
    tmp31 = tmp29 + tmp30
    tl.store(in_out_ptr0 + (x2), tmp31, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/qv/cqv6lvsog33w6e44dldtqzyefsgzlyojz4fl6igg7na56wer7c3j.py
# Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_8, x_10, x_11], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.addmm, aten._unsafe_view, aten.native_layer_norm]
# Source node to ATen node mapping:
#   expand => expand
#   flatten => view
#   x => convolution
#   x_1 => permute
#   x_10 => add_3
#   x_11 => add_4, add_5, mul_2, mul_3, rsqrt_1, sub_1, var_mean_1
#   x_2 => cat
#   x_3 => add
#   x_8 => add_tensor_35, view_6
# Graph fragment:
#   %arg3_1 : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %buf0 : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0" = PlaceHolder[target=buf0]
#   %arg2_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg4_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=arg4_1]
#   %arg10_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg10_1]
#   %mm_default_35 : Tensor "f32[197, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_35]
#   %add_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_3]
#   %getitem_10 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_10]
#   %buf18 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf18]
#   %arg11_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg11_1]
#   %arg12_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg12_1]
#   %expand : Tensor "f32[1, 1, 192][192, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%arg3_1, [1, -1, -1]), kwargs = {})
#   %convolution : Tensor "f32[1, 192, 14, 14][37632, 196, 14, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.convolution.default](args = (%arg0_1, %arg1_1, %arg2_1, [16, 16], [0, 0], [1, 1], False, [0, 0], 1), kwargs = {})
#   %view : Tensor "f32[1, 192, 196][37632, 196, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%convolution, [1, 192, 196]), kwargs = {})
#   %permute : Tensor "f32[1, 196, 192][37632, 1, 196]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view, [0, 2, 1]), kwargs = {})
#   %cat : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%expand, %permute], 1), kwargs = {})
#   %add : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%cat, %arg4_1), kwargs = {})
#   %add_tensor_35 : Tensor "f32[197, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg10_1, %mm_default_35), kwargs = {})
#   %view_6 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_35, [1, 197, 192]), kwargs = {})
#   %add_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %view_6), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_3, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_1 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_3, %getitem_10), kwargs = {})
#   %add_4 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_9, 1e-06), kwargs = {})
#   %rsqrt_1 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_2 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, %arg11_1), kwargs = {})
#   %add_5 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_3, %arg12_1), kwargs = {})
#   return %add_3,%getitem_10,%buf18,%add_5
triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'in_ptr6': '*fp32', 'out_ptr2': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 911616}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    x0 = xindex
    r0_1 = r0_index
    tmp17 = tl.load(in_ptr3 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp19 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.load(in_out_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp45 = tl.load(in_ptr5 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp47 = tl.load(in_ptr6 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tmp18 = tmp16 + tmp17
    tmp21 = tmp19 + tmp20
    tmp22 = tmp18 + tmp21
    tmp23 = tl.broadcast_to(tmp22, [XBLOCK, R0_BLOCK])
    tmp25 = tl.where(r0_mask & xmask, tmp23, 0)
    tmp26 = tl.broadcast_to(tmp23, [XBLOCK, R0_BLOCK])
    tmp28 = tl.where(r0_mask & xmask, tmp26, 0)
    tmp29 = tl.sum(tmp28, 1)[:, None].to(tl.float32)
    tmp30 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp31 = (tmp29 / tmp30)
    tmp32 = tmp23 - tmp31
    tmp33 = tmp32 * tmp32
    tmp34 = tl.broadcast_to(tmp33, [XBLOCK, R0_BLOCK])
    tmp36 = tl.where(r0_mask & xmask, tmp34, 0)
    tmp37 = tl.sum(tmp36, 1)[:, None].to(tl.float32)
    tmp38 = tmp22 - tmp31
    tmp39 = tl.full([1, 1], 192.0, tl.float32)
    tmp40 = (tmp37 / tmp39)
    tmp41 = tl.full([1, 1], 1e-06, tl.float32)
    tmp42 = tmp40 + tmp41
    tmp43 = libdevice.rsqrt(tmp42)
    tmp44 = tmp38 * tmp43
    tmp46 = tmp44 * tmp45
    tmp48 = tmp46 + tmp47
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp22, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp48, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2a/c2ap3sgpvvwdbb564zrgr7sfimt4uko7d432moq5kdt6hrvpzpmc.py
# Topologically Sorted Source Nodes: [x_12, x_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
# Source node to ATen node mapping:
#   x_12 => add_tensor_34, view_8
#   x_13 => add_6, erf, mul_4, mul_5, mul_6
# Graph fragment:
#   %arg14_1 : Tensor "f32[768][1]cuda:0" = PlaceHolder[target=arg14_1]
#   %mm_default_34 : Tensor "f32[197, 768][768, 1]cuda:0" = PlaceHolder[target=mm_default_34]
#   %add_tensor_34 : Tensor "f32[197, 768][768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg14_1, %mm_default_34), kwargs = {})
#   %view_8 : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_34, [1, 197, 768]), kwargs = {})
#   %mul_4 : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_8, 0.5), kwargs = {})
#   %mul_5 : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_8, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_5,), kwargs = {})
#   %add_6 : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_6 : Tensor "f32[1, 197, 768][151296, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, %add_6), kwargs = {})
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_addmm_gelu_4', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1818624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_addmm_gelu_4(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 151296
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 768)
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


# kernel path: /workspace/work/survey/cache/gd/cgdrg6geeklsgtjolslfu66zve66v4xh5iltmfsrzjk2sz5zdrw2.py
# Topologically Sorted Source Nodes: [x_15, x_17, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_15 => add_tensor_33, view_10
#   x_17 => add_7
#   x_18 => add_8, add_9, mul_7, mul_8, rsqrt_2, sub_2, var_mean_2
# Graph fragment:
#   %add_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_3]
#   %arg16_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_33 : Tensor "f32[197, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_33]
#   %getitem_12 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_12]
#   %buf25 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf25]
#   %arg17_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg17_1]
#   %arg18_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %add_tensor_33 : Tensor "f32[197, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_33), kwargs = {})
#   %view_10 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_33, [1, 197, 192]), kwargs = {})
#   %add_7 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_10), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_7, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_2 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_7, %getitem_12), kwargs = {})
#   %add_8 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_11, 1e-06), kwargs = {})
#   %rsqrt_2 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_8,), kwargs = {})
#   %mul_7 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_8 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_7, %arg17_1), kwargs = {})
#   %add_9 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_8, %arg18_1), kwargs = {})
#   return %getitem_12,%buf25,%add_9
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 607488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tl.load(in_ptr2 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp30, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/i4/ci4awwu6v2s2zy4tmgsgwtlkm7v2qkphqeztvoqxwt2iktv3tb4b.py
# Topologically Sorted Source Nodes: [x_15, x_17, x_21, x_23, x_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_15 => add_tensor_33, view_10
#   x_17 => add_7
#   x_21 => add_tensor_32, view_16
#   x_23 => add_10
#   x_24 => add_11, add_12, mul_10, mul_9, rsqrt_3, sub_3, var_mean_3
# Graph fragment:
#   %add_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_3]
#   %arg16_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg16_1]
#   %mm_default_33 : Tensor "f32[197, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_33]
#   %arg22_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %mm_default_32 : Tensor "f32[197, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default_32]
#   %add_10 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_10]
#   %getitem_21 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_21]
#   %buf37 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf37]
#   %arg23_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg23_1]
#   %arg24_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg24_1]
#   %add_tensor_33 : Tensor "f32[197, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg16_1, %mm_default_33), kwargs = {})
#   %view_10 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_33, [1, 197, 192]), kwargs = {})
#   %add_7 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_10), kwargs = {})
#   %add_tensor_32 : Tensor "f32[197, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg22_1, %mm_default_32), kwargs = {})
#   %view_16 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_32, [1, 197, 192]), kwargs = {})
#   %add_10 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_7, %view_16), kwargs = {})
#   %var_mean_3 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_3 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_21), kwargs = {})
#   %add_11 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_20, 1e-06), kwargs = {})
#   %rsqrt_3 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_9 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_3, %rsqrt_3), kwargs = {})
#   %mul_10 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %arg23_1), kwargs = {})
#   %add_12 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_10, %arg24_1), kwargs = {})
#   return %add_10,%getitem_21,%buf37,%add_12
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 7, 'num_store': 2, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1062144}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr2, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    tmp2 = tl.load(in_ptr1 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp6 = tl.load(in_ptr3 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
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
    tmp16 = (tl.full([1, 1], 192, tl.int32)).to(tl.float32)
    tmp17 = (tmp15 / tmp16)
    tmp18 = tmp9 - tmp17
    tmp19 = tmp18 * tmp18
    tmp20 = tl.broadcast_to(tmp19, [XBLOCK, R0_BLOCK])
    tmp22 = tl.where(r0_mask & xmask, tmp20, 0)
    tmp23 = tl.sum(tmp22, 1)[:, None].to(tl.float32)
    tmp24 = tmp8 - tmp17
    tmp25 = tl.full([1, 1], 192.0, tl.float32)
    tmp26 = (tmp23 / tmp25)
    tmp27 = tl.full([1, 1], 1e-06, tl.float32)
    tmp28 = tmp26 + tmp27
    tmp29 = libdevice.rsqrt(tmp28)
    tmp30 = tmp24 * tmp29
    tmp32 = tmp30 * tmp31
    tmp34 = tmp32 + tmp33
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr2 + (r0_1 + 192*x0), tmp34, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/ri/crirfsaldmfa5m5un2agw2auvqnnvkhkclvzryz5qtbasgpladxy.py
# Topologically Sorted Source Nodes: [x_158, x_160, x_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
# Source node to ATen node mapping:
#   x_158 => add_tensor, view_120
#   x_160 => add_84
#   x_161 => add_85, add_86, mul_84, mul_85, rsqrt_24, sub_24, var_mean_24
# Graph fragment:
#   %add_80 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0" = PlaceHolder[target=add_80]
#   %arg148_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg148_1]
#   %mm_default : Tensor "f32[197, 192][192, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %getitem_133 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=getitem_133]
#   %buf234 : Tensor "f32[1, 197, 1][197, 1, 197]cuda:0" = PlaceHolder[target=buf234]
#   %arg149_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg149_1]
#   %arg150_1 : Tensor "f32[192][1]cuda:0" = PlaceHolder[target=arg150_1]
#   %add_tensor : Tensor "f32[197, 192][192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%arg148_1, %mm_default), kwargs = {})
#   %view_120 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [1, 197, 192]), kwargs = {})
#   %add_84 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_80, %view_120), kwargs = {})
#   %var_mean_24 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_84, [2]), kwargs = {correction: 0, keepdim: True})
#   %sub_24 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_84, %getitem_133), kwargs = {})
#   %add_85 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_132, 1e-06), kwargs = {})
#   %rsqrt_24 : Tensor "f32[1, 197, 1][197, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_85,), kwargs = {})
#   %mul_84 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_24, %rsqrt_24), kwargs = {})
#   %mul_85 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_84, %arg149_1), kwargs = {})
#   %add_86 : Tensor "f32[1, 197, 192][37824, 192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_85, %arg150_1), kwargs = {})
#   return %getitem_133,%buf234,%add_86
triton_per_fused__unsafe_view_add_addmm_native_layer_norm_7 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_layer_norm_7', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_layer_norm_7', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 607488}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_layer_norm_7(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 197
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
    tmp2 = tl.load(in_ptr1 + (r0_1 + 192*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp27 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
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
    tmp23 = tl.full([1, 1], 1e-06, tl.float32)
    tmp24 = tmp22 + tmp23
    tmp25 = libdevice.rsqrt(tmp24)
    tmp26 = tmp20 * tmp25
    tmp28 = tmp26 * tmp27
    tmp30 = tmp28 + tmp29
    tl.store(in_out_ptr0 + (r0_1 + 192*x0), tmp30, r0_mask & xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1), ((1, 3, 224, 224), (192, 3, 16, 16)), ((150528, 50176, 224, 1), (768, 256, 16, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            # Topologically Sorted Source Nodes: [x], Original ATen: [aten.convolution]
            buf0 = extern_kernels.convolution(arg0_1, arg1_1, stride=(16, 16), padding=(0, 0), dilation=(1, 1), transposed=False, output_padding=(0, 0), groups=1, bias=None)
            assert_tensor_metadata(buf0, (1, 192, 14, 14), (37632, 196, 14, 1), torch.float32, 'torch.ops.aten.convolution.default')
            del arg0_1
            del arg1_1
            assert_size_stride_grouped((arg3_1, arg2_1, arg4_1), ((1, 1, 192), (192, ), (1, 197, 192)), ((192, 192, 1), (1, ), (37824, 192, 1)), 'input')
            buf1 = empty_strided_cuda((1, 197, 1, 2), (394, 2, 394, 1), torch.float32)
            buf2 = empty_strided_cuda((1, 197, 1, 2), (394, 2, 394, 1), torch.float32)
            buf3 = empty_strided_cuda((1, 197, 1, 2), (394, 2, 394, 1), torch.float32)
            # Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_red_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_0.run(arg3_1, buf0, arg2_1, arg4_1, buf1, buf2, buf3, 394, 96, stream=raw_stream0)
            buf4 = empty_strided_cuda((1, 197, 1), (197, 1, 197), torch.float32)
            buf5 = empty_strided_cuda((1, 197, 1), (197, 1, 197), torch.float32)
            # Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_1.run(buf1, buf2, buf3, buf4, buf5, 197, 2, stream=raw_stream0)
            del buf1
            del buf2
            del buf3
            assert_size_stride_grouped((arg5_1, arg6_1), ((192, ), (192, )), ((1, ), (1, )), 'input')
            buf7 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            buf8 = buf7; del buf7  # reuse
            # Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_5], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_add_cat_convolution_expand_native_layer_norm_transpose_view_2.run(buf8, arg3_1, buf0, arg2_1, arg4_1, buf4, buf5, arg5_1, arg6_1, 37824, stream=raw_stream0)
            del arg5_1
            del arg6_1
            del buf4
            del buf5
            assert_size_stride_grouped((arg8_1, arg7_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf9 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_5, linear], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(arg8_1, reinterpret_tensor(buf8, (197, 192), (192, 1), 0), reinterpret_tensor(arg7_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf9)
            del arg7_1
            del arg8_1
            # Topologically Sorted Source Nodes: [linear, reshape, qkv, unbind, x_6], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf9, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf9, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf9, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf9
            buf11 = buf10[0]
            assert_tensor_metadata(buf11, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf11, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf10
            assert_size_stride(arg9_1, (192, 192), (192, 1), 'input')
            buf15 = reinterpret_tensor(buf8, (197, 192), (192, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [transpose_1, x_7, x_8], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf11, (197, 192), (192, 1), 0), reinterpret_tensor(arg9_1, (192, 192), (1, 192), 0), out=buf15)
            del arg9_1
            assert_size_stride_grouped((arg10_1, arg11_1, arg12_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf16 = reinterpret_tensor(buf15, (1, 197, 192), (37824, 192, 1), 0); del buf15  # reuse
            buf20 = reinterpret_tensor(buf11, (1, 197, 192), (37824, 192, 1), 0); del buf11  # reuse
            # Topologically Sorted Source Nodes: [expand, x, flatten, x_1, x_2, x_3, x_8, x_10, x_11], Original ATen: [aten.expand, aten.convolution, aten.view, aten.transpose, aten.cat, aten.add, aten.addmm, aten._unsafe_view, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_cat_convolution_expand_native_layer_norm_transpose_view_3.run(buf16, arg3_1, buf0, arg2_1, arg4_1, arg10_1, arg11_1, arg12_1, buf20, 197, 192, stream=raw_stream0)
            del arg10_1
            del arg11_1
            del arg12_1
            del arg2_1
            del arg3_1
            del arg4_1
            del buf0
            assert_size_stride(arg13_1, (768, 192), (192, 1), 'input')
            buf21 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_11, x_12], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf20, (197, 192), (192, 1), 0), reinterpret_tensor(arg13_1, (192, 768), (1, 192), 0), out=buf21)
            del arg13_1
            del buf20
            assert_size_stride(arg14_1, (768, ), (1, ), 'input')
            buf22 = reinterpret_tensor(buf21, (1, 197, 768), (151296, 768, 1), 0); del buf21  # reuse
            # Topologically Sorted Source Nodes: [x_12, x_13], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf22, arg14_1, 151296, stream=raw_stream0)
            del arg14_1
            assert_size_stride(arg15_1, (192, 768), (768, 1), 'input')
            buf23 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_12, x_13, x_15], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf22, (197, 768), (768, 1), 0), reinterpret_tensor(arg15_1, (768, 192), (1, 768), 0), out=buf23)
            del arg15_1
            del buf22
            assert_size_stride_grouped((arg16_1, arg17_1, arg18_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf27 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_15, x_17, x_18], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf16, arg16_1, buf23, arg17_1, arg18_1, buf27, 197, 192, stream=raw_stream0)
            del arg17_1
            del arg18_1
            assert_size_stride_grouped((arg20_1, arg19_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf28 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_15, x_17, x_18, linear_4], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg20_1, reinterpret_tensor(buf27, (197, 192), (192, 1), 0), reinterpret_tensor(arg19_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf28)
            del arg19_1
            del arg20_1
            # Topologically Sorted Source Nodes: [linear_4, reshape_2, qkv_1, unbind_1, x_19], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf29 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf28, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf28, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf28, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf28
            buf30 = buf29[0]
            assert_tensor_metadata(buf30, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf30, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf29
            assert_size_stride(arg21_1, (192, 192), (192, 1), 'input')
            buf34 = reinterpret_tensor(buf27, (197, 192), (192, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [transpose_2, x_20, x_21], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf30, (197, 192), (192, 1), 0), reinterpret_tensor(arg21_1, (192, 192), (1, 192), 0), out=buf34)
            del arg21_1
            assert_size_stride_grouped((arg22_1, arg23_1, arg24_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf35 = buf16; del buf16  # reuse
            buf39 = reinterpret_tensor(buf30, (1, 197, 192), (37824, 192, 1), 0); del buf30  # reuse
            # Topologically Sorted Source Nodes: [x_15, x_17, x_21, x_23, x_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf35, arg16_1, buf23, arg22_1, buf34, arg23_1, arg24_1, buf39, 197, 192, stream=raw_stream0)
            del arg16_1
            del arg22_1
            del arg23_1
            del arg24_1
            del buf23
            del buf34
            assert_size_stride(arg25_1, (768, 192), (192, 1), 'input')
            buf40 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_24, x_25], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf39, (197, 192), (192, 1), 0), reinterpret_tensor(arg25_1, (192, 768), (1, 192), 0), out=buf40)
            del arg25_1
            del buf39
            assert_size_stride(arg26_1, (768, ), (1, ), 'input')
            buf41 = reinterpret_tensor(buf40, (1, 197, 768), (151296, 768, 1), 0); del buf40  # reuse
            # Topologically Sorted Source Nodes: [x_25, x_26], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf41, arg26_1, 151296, stream=raw_stream0)
            del arg26_1
            assert_size_stride(arg27_1, (192, 768), (768, 1), 'input')
            buf42 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_25, x_26, x_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf41, (197, 768), (768, 1), 0), reinterpret_tensor(arg27_1, (768, 192), (1, 768), 0), out=buf42)
            del arg27_1
            del buf41
            assert_size_stride_grouped((arg28_1, arg29_1, arg30_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf46 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28, x_30, x_31], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf35, arg28_1, buf42, arg29_1, arg30_1, buf46, 197, 192, stream=raw_stream0)
            del arg29_1
            del arg30_1
            assert_size_stride_grouped((arg32_1, arg31_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf47 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_28, x_30, x_31, linear_8], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg32_1, reinterpret_tensor(buf46, (197, 192), (192, 1), 0), reinterpret_tensor(arg31_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf47)
            del arg31_1
            del arg32_1
            # Topologically Sorted Source Nodes: [linear_8, reshape_4, qkv_2, unbind_2, x_32], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf48 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf47, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf47, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf47, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf47
            buf49 = buf48[0]
            assert_tensor_metadata(buf49, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf49, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf48
            assert_size_stride(arg33_1, (192, 192), (192, 1), 'input')
            buf53 = reinterpret_tensor(buf46, (197, 192), (192, 1), 0); del buf46  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, x_33, x_34], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf49, (197, 192), (192, 1), 0), reinterpret_tensor(arg33_1, (192, 192), (1, 192), 0), out=buf53)
            del arg33_1
            assert_size_stride_grouped((arg34_1, arg35_1, arg36_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf54 = buf35; del buf35  # reuse
            buf58 = reinterpret_tensor(buf49, (1, 197, 192), (37824, 192, 1), 0); del buf49  # reuse
            # Topologically Sorted Source Nodes: [x_28, x_30, x_34, x_36, x_37], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf54, arg28_1, buf42, arg34_1, buf53, arg35_1, arg36_1, buf58, 197, 192, stream=raw_stream0)
            del arg28_1
            del arg34_1
            del arg35_1
            del arg36_1
            del buf42
            del buf53
            assert_size_stride(arg37_1, (768, 192), (192, 1), 'input')
            buf59 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_37, x_38], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf58, (197, 192), (192, 1), 0), reinterpret_tensor(arg37_1, (192, 768), (1, 192), 0), out=buf59)
            del arg37_1
            del buf58
            assert_size_stride(arg38_1, (768, ), (1, ), 'input')
            buf60 = reinterpret_tensor(buf59, (1, 197, 768), (151296, 768, 1), 0); del buf59  # reuse
            # Topologically Sorted Source Nodes: [x_38, x_39], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf60, arg38_1, 151296, stream=raw_stream0)
            del arg38_1
            assert_size_stride(arg39_1, (192, 768), (768, 1), 'input')
            buf61 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_38, x_39, x_41], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf60, (197, 768), (768, 1), 0), reinterpret_tensor(arg39_1, (768, 192), (1, 768), 0), out=buf61)
            del arg39_1
            del buf60
            assert_size_stride_grouped((arg40_1, arg41_1, arg42_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf65 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_41, x_43, x_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf54, arg40_1, buf61, arg41_1, arg42_1, buf65, 197, 192, stream=raw_stream0)
            del arg41_1
            del arg42_1
            assert_size_stride_grouped((arg44_1, arg43_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf66 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_41, x_43, x_44, linear_12], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg44_1, reinterpret_tensor(buf65, (197, 192), (192, 1), 0), reinterpret_tensor(arg43_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf66)
            del arg43_1
            del arg44_1
            # Topologically Sorted Source Nodes: [linear_12, reshape_6, qkv_3, unbind_3, x_45], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf67 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf66, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf66, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf66, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf66
            buf68 = buf67[0]
            assert_tensor_metadata(buf68, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf68, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf67
            assert_size_stride(arg45_1, (192, 192), (192, 1), 'input')
            buf72 = reinterpret_tensor(buf65, (197, 192), (192, 1), 0); del buf65  # reuse
            # Topologically Sorted Source Nodes: [transpose_4, x_46, x_47], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf68, (197, 192), (192, 1), 0), reinterpret_tensor(arg45_1, (192, 192), (1, 192), 0), out=buf72)
            del arg45_1
            assert_size_stride_grouped((arg46_1, arg47_1, arg48_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf73 = buf54; del buf54  # reuse
            buf77 = reinterpret_tensor(buf68, (1, 197, 192), (37824, 192, 1), 0); del buf68  # reuse
            # Topologically Sorted Source Nodes: [x_41, x_43, x_47, x_49, x_50], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf73, arg40_1, buf61, arg46_1, buf72, arg47_1, arg48_1, buf77, 197, 192, stream=raw_stream0)
            del arg40_1
            del arg46_1
            del arg47_1
            del arg48_1
            del buf61
            del buf72
            assert_size_stride(arg49_1, (768, 192), (192, 1), 'input')
            buf78 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_50, x_51], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf77, (197, 192), (192, 1), 0), reinterpret_tensor(arg49_1, (192, 768), (1, 192), 0), out=buf78)
            del arg49_1
            del buf77
            assert_size_stride(arg50_1, (768, ), (1, ), 'input')
            buf79 = reinterpret_tensor(buf78, (1, 197, 768), (151296, 768, 1), 0); del buf78  # reuse
            # Topologically Sorted Source Nodes: [x_51, x_52], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf79, arg50_1, 151296, stream=raw_stream0)
            del arg50_1
            assert_size_stride(arg51_1, (192, 768), (768, 1), 'input')
            buf80 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_51, x_52, x_54], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf79, (197, 768), (768, 1), 0), reinterpret_tensor(arg51_1, (768, 192), (1, 768), 0), out=buf80)
            del arg51_1
            del buf79
            assert_size_stride_grouped((arg52_1, arg53_1, arg54_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf84 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_54, x_56, x_57], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf73, arg52_1, buf80, arg53_1, arg54_1, buf84, 197, 192, stream=raw_stream0)
            del arg53_1
            del arg54_1
            assert_size_stride_grouped((arg56_1, arg55_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf85 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_54, x_56, x_57, linear_16], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg56_1, reinterpret_tensor(buf84, (197, 192), (192, 1), 0), reinterpret_tensor(arg55_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf85)
            del arg55_1
            del arg56_1
            # Topologically Sorted Source Nodes: [linear_16, reshape_8, qkv_4, unbind_4, x_58], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf86 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf85, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf85, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf85, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf85
            buf87 = buf86[0]
            assert_tensor_metadata(buf87, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf87, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf86
            assert_size_stride(arg57_1, (192, 192), (192, 1), 'input')
            buf91 = reinterpret_tensor(buf84, (197, 192), (192, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [transpose_5, x_59, x_60], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf87, (197, 192), (192, 1), 0), reinterpret_tensor(arg57_1, (192, 192), (1, 192), 0), out=buf91)
            del arg57_1
            assert_size_stride_grouped((arg58_1, arg59_1, arg60_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf92 = buf73; del buf73  # reuse
            buf96 = reinterpret_tensor(buf87, (1, 197, 192), (37824, 192, 1), 0); del buf87  # reuse
            # Topologically Sorted Source Nodes: [x_54, x_56, x_60, x_62, x_63], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf92, arg52_1, buf80, arg58_1, buf91, arg59_1, arg60_1, buf96, 197, 192, stream=raw_stream0)
            del arg52_1
            del arg58_1
            del arg59_1
            del arg60_1
            del buf80
            del buf91
            assert_size_stride(arg61_1, (768, 192), (192, 1), 'input')
            buf97 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_63, x_64], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf96, (197, 192), (192, 1), 0), reinterpret_tensor(arg61_1, (192, 768), (1, 192), 0), out=buf97)
            del arg61_1
            del buf96
            assert_size_stride(arg62_1, (768, ), (1, ), 'input')
            buf98 = reinterpret_tensor(buf97, (1, 197, 768), (151296, 768, 1), 0); del buf97  # reuse
            # Topologically Sorted Source Nodes: [x_64, x_65], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf98, arg62_1, 151296, stream=raw_stream0)
            del arg62_1
            assert_size_stride(arg63_1, (192, 768), (768, 1), 'input')
            buf99 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_64, x_65, x_67], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf98, (197, 768), (768, 1), 0), reinterpret_tensor(arg63_1, (768, 192), (1, 768), 0), out=buf99)
            del arg63_1
            del buf98
            assert_size_stride_grouped((arg64_1, arg65_1, arg66_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf103 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_67, x_69, x_70], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf92, arg64_1, buf99, arg65_1, arg66_1, buf103, 197, 192, stream=raw_stream0)
            del arg65_1
            del arg66_1
            assert_size_stride_grouped((arg68_1, arg67_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf104 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_67, x_69, x_70, linear_20], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg68_1, reinterpret_tensor(buf103, (197, 192), (192, 1), 0), reinterpret_tensor(arg67_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf104)
            del arg67_1
            del arg68_1
            # Topologically Sorted Source Nodes: [linear_20, reshape_10, qkv_5, unbind_5, x_71], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf105 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf104, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf104, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf104, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf104
            buf106 = buf105[0]
            assert_tensor_metadata(buf106, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf106, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf105
            assert_size_stride(arg69_1, (192, 192), (192, 1), 'input')
            buf110 = reinterpret_tensor(buf103, (197, 192), (192, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [transpose_6, x_72, x_73], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf106, (197, 192), (192, 1), 0), reinterpret_tensor(arg69_1, (192, 192), (1, 192), 0), out=buf110)
            del arg69_1
            assert_size_stride_grouped((arg70_1, arg71_1, arg72_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf111 = buf92; del buf92  # reuse
            buf115 = reinterpret_tensor(buf106, (1, 197, 192), (37824, 192, 1), 0); del buf106  # reuse
            # Topologically Sorted Source Nodes: [x_67, x_69, x_73, x_75, x_76], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf111, arg64_1, buf99, arg70_1, buf110, arg71_1, arg72_1, buf115, 197, 192, stream=raw_stream0)
            del arg64_1
            del arg70_1
            del arg71_1
            del arg72_1
            del buf110
            del buf99
            assert_size_stride(arg73_1, (768, 192), (192, 1), 'input')
            buf116 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_76, x_77], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf115, (197, 192), (192, 1), 0), reinterpret_tensor(arg73_1, (192, 768), (1, 192), 0), out=buf116)
            del arg73_1
            del buf115
            assert_size_stride(arg74_1, (768, ), (1, ), 'input')
            buf117 = reinterpret_tensor(buf116, (1, 197, 768), (151296, 768, 1), 0); del buf116  # reuse
            # Topologically Sorted Source Nodes: [x_77, x_78], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf117, arg74_1, 151296, stream=raw_stream0)
            del arg74_1
            assert_size_stride(arg75_1, (192, 768), (768, 1), 'input')
            buf118 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_77, x_78, x_80], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf117, (197, 768), (768, 1), 0), reinterpret_tensor(arg75_1, (768, 192), (1, 768), 0), out=buf118)
            del arg75_1
            del buf117
            assert_size_stride_grouped((arg76_1, arg77_1, arg78_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf122 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_80, x_82, x_83], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf111, arg76_1, buf118, arg77_1, arg78_1, buf122, 197, 192, stream=raw_stream0)
            del arg77_1
            del arg78_1
            assert_size_stride_grouped((arg80_1, arg79_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf123 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_80, x_82, x_83, linear_24], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg80_1, reinterpret_tensor(buf122, (197, 192), (192, 1), 0), reinterpret_tensor(arg79_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf123)
            del arg79_1
            del arg80_1
            # Topologically Sorted Source Nodes: [linear_24, reshape_12, qkv_6, unbind_6, x_84], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf124 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf123, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf123, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf123, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf123
            buf125 = buf124[0]
            assert_tensor_metadata(buf125, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf125, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf124
            assert_size_stride(arg81_1, (192, 192), (192, 1), 'input')
            buf129 = reinterpret_tensor(buf122, (197, 192), (192, 1), 0); del buf122  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, x_85, x_86], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf125, (197, 192), (192, 1), 0), reinterpret_tensor(arg81_1, (192, 192), (1, 192), 0), out=buf129)
            del arg81_1
            assert_size_stride_grouped((arg82_1, arg83_1, arg84_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf130 = buf111; del buf111  # reuse
            buf134 = reinterpret_tensor(buf125, (1, 197, 192), (37824, 192, 1), 0); del buf125  # reuse
            # Topologically Sorted Source Nodes: [x_80, x_82, x_86, x_88, x_89], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf130, arg76_1, buf118, arg82_1, buf129, arg83_1, arg84_1, buf134, 197, 192, stream=raw_stream0)
            del arg76_1
            del arg82_1
            del arg83_1
            del arg84_1
            del buf118
            del buf129
            assert_size_stride(arg85_1, (768, 192), (192, 1), 'input')
            buf135 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_89, x_90], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf134, (197, 192), (192, 1), 0), reinterpret_tensor(arg85_1, (192, 768), (1, 192), 0), out=buf135)
            del arg85_1
            del buf134
            assert_size_stride(arg86_1, (768, ), (1, ), 'input')
            buf136 = reinterpret_tensor(buf135, (1, 197, 768), (151296, 768, 1), 0); del buf135  # reuse
            # Topologically Sorted Source Nodes: [x_90, x_91], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf136, arg86_1, 151296, stream=raw_stream0)
            del arg86_1
            assert_size_stride(arg87_1, (192, 768), (768, 1), 'input')
            buf137 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_90, x_91, x_93], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf136, (197, 768), (768, 1), 0), reinterpret_tensor(arg87_1, (768, 192), (1, 768), 0), out=buf137)
            del arg87_1
            del buf136
            assert_size_stride_grouped((arg88_1, arg89_1, arg90_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf141 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_93, x_95, x_96], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf130, arg88_1, buf137, arg89_1, arg90_1, buf141, 197, 192, stream=raw_stream0)
            del arg89_1
            del arg90_1
            assert_size_stride_grouped((arg92_1, arg91_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf142 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_93, x_95, x_96, linear_28], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg92_1, reinterpret_tensor(buf141, (197, 192), (192, 1), 0), reinterpret_tensor(arg91_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf142)
            del arg91_1
            del arg92_1
            # Topologically Sorted Source Nodes: [linear_28, reshape_14, qkv_7, unbind_7, x_97], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf143 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf142, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf142, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf142, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf142
            buf144 = buf143[0]
            assert_tensor_metadata(buf144, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf144, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf143
            assert_size_stride(arg93_1, (192, 192), (192, 1), 'input')
            buf148 = reinterpret_tensor(buf141, (197, 192), (192, 1), 0); del buf141  # reuse
            # Topologically Sorted Source Nodes: [transpose_8, x_98, x_99], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf144, (197, 192), (192, 1), 0), reinterpret_tensor(arg93_1, (192, 192), (1, 192), 0), out=buf148)
            del arg93_1
            assert_size_stride_grouped((arg94_1, arg95_1, arg96_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf149 = buf130; del buf130  # reuse
            buf153 = reinterpret_tensor(buf144, (1, 197, 192), (37824, 192, 1), 0); del buf144  # reuse
            # Topologically Sorted Source Nodes: [x_93, x_95, x_99, x_101, x_102], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf149, arg88_1, buf137, arg94_1, buf148, arg95_1, arg96_1, buf153, 197, 192, stream=raw_stream0)
            del arg88_1
            del arg94_1
            del arg95_1
            del arg96_1
            del buf137
            del buf148
            assert_size_stride(arg97_1, (768, 192), (192, 1), 'input')
            buf154 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_102, x_103], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf153, (197, 192), (192, 1), 0), reinterpret_tensor(arg97_1, (192, 768), (1, 192), 0), out=buf154)
            del arg97_1
            del buf153
            assert_size_stride(arg98_1, (768, ), (1, ), 'input')
            buf155 = reinterpret_tensor(buf154, (1, 197, 768), (151296, 768, 1), 0); del buf154  # reuse
            # Topologically Sorted Source Nodes: [x_103, x_104], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf155, arg98_1, 151296, stream=raw_stream0)
            del arg98_1
            assert_size_stride(arg99_1, (192, 768), (768, 1), 'input')
            buf156 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_103, x_104, x_106], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf155, (197, 768), (768, 1), 0), reinterpret_tensor(arg99_1, (768, 192), (1, 768), 0), out=buf156)
            del arg99_1
            del buf155
            assert_size_stride_grouped((arg100_1, arg101_1, arg102_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf160 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_106, x_108, x_109], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf149, arg100_1, buf156, arg101_1, arg102_1, buf160, 197, 192, stream=raw_stream0)
            del arg101_1
            del arg102_1
            assert_size_stride_grouped((arg104_1, arg103_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf161 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_106, x_108, x_109, linear_32], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg104_1, reinterpret_tensor(buf160, (197, 192), (192, 1), 0), reinterpret_tensor(arg103_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf161)
            del arg103_1
            del arg104_1
            # Topologically Sorted Source Nodes: [linear_32, reshape_16, qkv_8, unbind_8, x_110], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf162 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf161, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf161, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf161, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf161
            buf163 = buf162[0]
            assert_tensor_metadata(buf163, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf163, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf162
            assert_size_stride(arg105_1, (192, 192), (192, 1), 'input')
            buf167 = reinterpret_tensor(buf160, (197, 192), (192, 1), 0); del buf160  # reuse
            # Topologically Sorted Source Nodes: [transpose_9, x_111, x_112], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf163, (197, 192), (192, 1), 0), reinterpret_tensor(arg105_1, (192, 192), (1, 192), 0), out=buf167)
            del arg105_1
            assert_size_stride_grouped((arg106_1, arg107_1, arg108_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf168 = buf149; del buf149  # reuse
            buf172 = reinterpret_tensor(buf163, (1, 197, 192), (37824, 192, 1), 0); del buf163  # reuse
            # Topologically Sorted Source Nodes: [x_106, x_108, x_112, x_114, x_115], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf168, arg100_1, buf156, arg106_1, buf167, arg107_1, arg108_1, buf172, 197, 192, stream=raw_stream0)
            del arg100_1
            del arg106_1
            del arg107_1
            del arg108_1
            del buf156
            del buf167
            assert_size_stride(arg109_1, (768, 192), (192, 1), 'input')
            buf173 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_115, x_116], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf172, (197, 192), (192, 1), 0), reinterpret_tensor(arg109_1, (192, 768), (1, 192), 0), out=buf173)
            del arg109_1
            del buf172
            assert_size_stride(arg110_1, (768, ), (1, ), 'input')
            buf174 = reinterpret_tensor(buf173, (1, 197, 768), (151296, 768, 1), 0); del buf173  # reuse
            # Topologically Sorted Source Nodes: [x_116, x_117], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf174, arg110_1, 151296, stream=raw_stream0)
            del arg110_1
            assert_size_stride(arg111_1, (192, 768), (768, 1), 'input')
            buf175 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_116, x_117, x_119], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf174, (197, 768), (768, 1), 0), reinterpret_tensor(arg111_1, (768, 192), (1, 768), 0), out=buf175)
            del arg111_1
            del buf174
            assert_size_stride_grouped((arg112_1, arg113_1, arg114_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf179 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_119, x_121, x_122], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf168, arg112_1, buf175, arg113_1, arg114_1, buf179, 197, 192, stream=raw_stream0)
            del arg113_1
            del arg114_1
            assert_size_stride_grouped((arg116_1, arg115_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf180 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_119, x_121, x_122, linear_36], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg116_1, reinterpret_tensor(buf179, (197, 192), (192, 1), 0), reinterpret_tensor(arg115_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf180)
            del arg115_1
            del arg116_1
            # Topologically Sorted Source Nodes: [linear_36, reshape_18, qkv_9, unbind_9, x_123], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf181 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf180, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf180, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf180, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf180
            buf182 = buf181[0]
            assert_tensor_metadata(buf182, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf182, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf181
            assert_size_stride(arg117_1, (192, 192), (192, 1), 'input')
            buf186 = reinterpret_tensor(buf179, (197, 192), (192, 1), 0); del buf179  # reuse
            # Topologically Sorted Source Nodes: [transpose_10, x_124, x_125], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf182, (197, 192), (192, 1), 0), reinterpret_tensor(arg117_1, (192, 192), (1, 192), 0), out=buf186)
            del arg117_1
            assert_size_stride_grouped((arg118_1, arg119_1, arg120_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf187 = buf168; del buf168  # reuse
            buf191 = reinterpret_tensor(buf182, (1, 197, 192), (37824, 192, 1), 0); del buf182  # reuse
            # Topologically Sorted Source Nodes: [x_119, x_121, x_125, x_127, x_128], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf187, arg112_1, buf175, arg118_1, buf186, arg119_1, arg120_1, buf191, 197, 192, stream=raw_stream0)
            del arg112_1
            del arg118_1
            del arg119_1
            del arg120_1
            del buf175
            del buf186
            assert_size_stride(arg121_1, (768, 192), (192, 1), 'input')
            buf192 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_128, x_129], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf191, (197, 192), (192, 1), 0), reinterpret_tensor(arg121_1, (192, 768), (1, 192), 0), out=buf192)
            del arg121_1
            del buf191
            assert_size_stride(arg122_1, (768, ), (1, ), 'input')
            buf193 = reinterpret_tensor(buf192, (1, 197, 768), (151296, 768, 1), 0); del buf192  # reuse
            # Topologically Sorted Source Nodes: [x_129, x_130], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf193, arg122_1, 151296, stream=raw_stream0)
            del arg122_1
            assert_size_stride(arg123_1, (192, 768), (768, 1), 'input')
            buf194 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_129, x_130, x_132], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf193, (197, 768), (768, 1), 0), reinterpret_tensor(arg123_1, (768, 192), (1, 768), 0), out=buf194)
            del arg123_1
            del buf193
            assert_size_stride_grouped((arg124_1, arg125_1, arg126_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf198 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_132, x_134, x_135], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf187, arg124_1, buf194, arg125_1, arg126_1, buf198, 197, 192, stream=raw_stream0)
            del arg125_1
            del arg126_1
            assert_size_stride_grouped((arg128_1, arg127_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf199 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_132, x_134, x_135, linear_40], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg128_1, reinterpret_tensor(buf198, (197, 192), (192, 1), 0), reinterpret_tensor(arg127_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf199)
            del arg127_1
            del arg128_1
            # Topologically Sorted Source Nodes: [linear_40, reshape_20, qkv_10, unbind_10, x_136], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf200 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf199, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf199, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf199, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf199
            buf201 = buf200[0]
            assert_tensor_metadata(buf201, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf201, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf200
            assert_size_stride(arg129_1, (192, 192), (192, 1), 'input')
            buf205 = reinterpret_tensor(buf198, (197, 192), (192, 1), 0); del buf198  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, x_137, x_138], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf201, (197, 192), (192, 1), 0), reinterpret_tensor(arg129_1, (192, 192), (1, 192), 0), out=buf205)
            del arg129_1
            assert_size_stride_grouped((arg130_1, arg131_1, arg132_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf206 = buf187; del buf187  # reuse
            buf210 = reinterpret_tensor(buf201, (1, 197, 192), (37824, 192, 1), 0); del buf201  # reuse
            # Topologically Sorted Source Nodes: [x_132, x_134, x_138, x_140, x_141], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf206, arg124_1, buf194, arg130_1, buf205, arg131_1, arg132_1, buf210, 197, 192, stream=raw_stream0)
            del arg124_1
            del arg130_1
            del arg131_1
            del arg132_1
            del buf194
            del buf205
            assert_size_stride(arg133_1, (768, 192), (192, 1), 'input')
            buf211 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_141, x_142], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf210, (197, 192), (192, 1), 0), reinterpret_tensor(arg133_1, (192, 768), (1, 192), 0), out=buf211)
            del arg133_1
            del buf210
            assert_size_stride(arg134_1, (768, ), (1, ), 'input')
            buf212 = reinterpret_tensor(buf211, (1, 197, 768), (151296, 768, 1), 0); del buf211  # reuse
            # Topologically Sorted Source Nodes: [x_142, x_143], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf212, arg134_1, 151296, stream=raw_stream0)
            del arg134_1
            assert_size_stride(arg135_1, (192, 768), (768, 1), 'input')
            buf213 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_142, x_143, x_145], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf212, (197, 768), (768, 1), 0), reinterpret_tensor(arg135_1, (768, 192), (1, 768), 0), out=buf213)
            del arg135_1
            del buf212
            assert_size_stride_grouped((arg136_1, arg137_1, arg138_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf217 = empty_strided_cuda((1, 197, 192), (37824, 192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_145, x_147, x_148], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_5.run(buf206, arg136_1, buf213, arg137_1, arg138_1, buf217, 197, 192, stream=raw_stream0)
            del arg137_1
            del arg138_1
            assert_size_stride_grouped((arg140_1, arg139_1), ((576, ), (576, 192)), ((1, ), (192, 1)), 'input')
            buf218 = empty_strided_cuda((197, 576), (576, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_145, x_147, x_148, linear_44], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.view, aten.t]
            extern_kernels.addmm(arg140_1, reinterpret_tensor(buf217, (197, 192), (192, 1), 0), reinterpret_tensor(arg139_1, (192, 576), (1, 192), 0), alpha=1, beta=1, out=buf218)
            del arg139_1
            del arg140_1
            # Topologically Sorted Source Nodes: [linear_44, reshape_22, qkv_11, unbind_11, x_149], Original ATen: [aten._unsafe_view, aten.view, aten.permute, aten.unbind, aten._scaled_dot_product_efficient_attention]
            buf219 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf218, (1, 3, 197, 64), (113472, 64, 576, 1), 0), reinterpret_tensor(buf218, (1, 3, 197, 64), (113472, 64, 576, 1), 192), reinterpret_tensor(buf218, (1, 3, 197, 64), (113472, 64, 576, 1), 384), None, False)
            del buf218
            buf220 = buf219[0]
            assert_tensor_metadata(buf220, (1, 3, 197, 64), (37824, 64, 192, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf220, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf219
            assert_size_stride(arg141_1, (192, 192), (192, 1), 'input')
            buf224 = reinterpret_tensor(buf217, (197, 192), (192, 1), 0); del buf217  # reuse
            # Topologically Sorted Source Nodes: [transpose_12, x_150, x_151], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf220, (197, 192), (192, 1), 0), reinterpret_tensor(arg141_1, (192, 192), (1, 192), 0), out=buf224)
            del arg141_1
            assert_size_stride_grouped((arg142_1, arg143_1, arg144_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf225 = buf206; del buf206  # reuse
            buf229 = reinterpret_tensor(buf220, (1, 197, 192), (37824, 192, 1), 0); del buf220  # reuse
            # Topologically Sorted Source Nodes: [x_145, x_147, x_151, x_153, x_154], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_6.run(buf225, arg136_1, buf213, arg142_1, buf224, arg143_1, arg144_1, buf229, 197, 192, stream=raw_stream0)
            del arg136_1
            del arg142_1
            del arg143_1
            del arg144_1
            del buf213
            del buf224
            assert_size_stride(arg145_1, (768, 192), (192, 1), 'input')
            buf230 = empty_strided_cuda((197, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_154, x_155], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf229, (197, 192), (192, 1), 0), reinterpret_tensor(arg145_1, (192, 768), (1, 192), 0), out=buf230)
            del arg145_1
            del buf229
            assert_size_stride(arg146_1, (768, ), (1, ), 'input')
            buf231 = reinterpret_tensor(buf230, (1, 197, 768), (151296, 768, 1), 0); del buf230  # reuse
            # Topologically Sorted Source Nodes: [x_155, x_156], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_addmm_gelu_4.run(buf231, arg146_1, 151296, stream=raw_stream0)
            del arg146_1
            assert_size_stride(arg147_1, (192, 768), (768, 1), 'input')
            buf232 = empty_strided_cuda((197, 192), (192, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_155, x_156, x_158], Original ATen: [aten.addmm, aten._unsafe_view, aten.gelu, aten.view, aten.t]
            extern_kernels.mm(reinterpret_tensor(buf231, (197, 768), (768, 1), 0), reinterpret_tensor(arg147_1, (768, 192), (1, 768), 0), out=buf232)
            del arg147_1
            del buf231
            assert_size_stride_grouped((arg148_1, arg149_1, arg150_1), ((192, ), (192, ), (192, )), ((1, ), (1, ), (1, )), 'input')
            buf236 = buf225; del buf225  # reuse
            # Topologically Sorted Source Nodes: [x_158, x_160, x_161], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_layer_norm_7.run(buf236, arg148_1, buf232, arg149_1, arg150_1, 197, 192, stream=raw_stream0)
            del arg148_1
            del arg149_1
            del arg150_1
            del buf232
            assert_size_stride_grouped((arg152_1, arg151_1), ((1000, ), (1000, 192)), ((1, ), (192, 1)), 'input')
            buf237 = empty_strided_cuda((1, 1000), (1000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [x_158, x_160, x_161, x_162, x_164], Original ATen: [aten.addmm, aten._unsafe_view, aten.add, aten.native_layer_norm, aten.select, aten.t]
            extern_kernels.addmm(arg152_1, reinterpret_tensor(buf236, (1, 192), (0, 1), 0), reinterpret_tensor(arg151_1, (192, 1000), (1, 192), 0), alpha=1, beta=1, out=buf237)
            del arg151_1
            del arg152_1
            del buf236
        return (buf237, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((1, 3, 224, 224), (150528, 50176, 224, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((192, 3, 16, 16), (768, 256, 16, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((1, 1, 192), (192, 192, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((1, 197, 192), (37824, 192, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg59_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg60_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg61_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg62_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg63_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg64_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg65_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg66_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg67_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg68_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg69_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg70_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg71_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg72_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg73_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg74_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg75_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg76_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg77_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg78_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg79_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg80_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg81_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg82_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg83_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg84_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg85_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg86_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg87_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg88_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg89_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg90_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg91_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg92_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg93_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg94_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg95_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg96_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg97_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg98_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg99_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg100_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg101_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg102_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg103_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg104_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg105_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg106_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg107_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg108_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg109_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg110_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg111_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg112_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg113_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg114_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg115_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg116_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg117_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg118_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg119_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg120_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg121_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg122_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg123_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg124_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg125_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg126_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg127_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg128_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg129_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg130_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg131_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg132_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg133_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg134_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg135_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg136_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg137_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg138_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg139_1 = rand_strided((576, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg140_1 = rand_strided((576, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg141_1 = rand_strided((192, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg142_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg143_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg144_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg145_1 = rand_strided((768, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg146_1 = rand_strided((768, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg147_1 = rand_strided((192, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg148_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg149_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg150_1 = rand_strided((192, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg151_1 = rand_strided((1000, 192), (192, 1), device='cuda:0', dtype=torch.float32)
    arg152_1 = rand_strided((1000, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1, arg59_1, arg60_1, arg61_1, arg62_1, arg63_1, arg64_1, arg65_1, arg66_1, arg67_1, arg68_1, arg69_1, arg70_1, arg71_1, arg72_1, arg73_1, arg74_1, arg75_1, arg76_1, arg77_1, arg78_1, arg79_1, arg80_1, arg81_1, arg82_1, arg83_1, arg84_1, arg85_1, arg86_1, arg87_1, arg88_1, arg89_1, arg90_1, arg91_1, arg92_1, arg93_1, arg94_1, arg95_1, arg96_1, arg97_1, arg98_1, arg99_1, arg100_1, arg101_1, arg102_1, arg103_1, arg104_1, arg105_1, arg106_1, arg107_1, arg108_1, arg109_1, arg110_1, arg111_1, arg112_1, arg113_1, arg114_1, arg115_1, arg116_1, arg117_1, arg118_1, arg119_1, arg120_1, arg121_1, arg122_1, arg123_1, arg124_1, arg125_1, arg126_1, arg127_1, arg128_1, arg129_1, arg130_1, arg131_1, arg132_1, arg133_1, arg134_1, arg135_1, arg136_1, arg137_1, arg138_1, arg139_1, arg140_1, arg141_1, arg142_1, arg143_1, arg144_1, arg145_1, arg146_1, arg147_1, arg148_1, arg149_1, arg150_1, arg151_1, arg152_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

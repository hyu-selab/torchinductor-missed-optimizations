# AOT ID: ['1_inference']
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


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/rh/crhehmumssd25sf3mbteqagzt6akdgkuzwk5q6uxlqwqr3uhvlgv.py
# Topologically Sorted Source Nodes: [h, pow_1, mean, add, rsqrt, mul, mul_1], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add => add
#   h => embedding
#   mean => mean
#   mul => mul
#   mul_1 => mul_1
#   pow_1 => pow_1
#   rsqrt => rsqrt
# Graph fragment:
#   %arg0_1 : Tensor "i64[2, 128][128, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f32[32000, 288][288, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %buf0 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf0]
#   %arg4_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg4_1]
#   %embedding : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %pow_1 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%embedding, 2), kwargs = {})
#   %mean : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_1, [-1], True), kwargs = {})
#   %add : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean, 1e-05), kwargs = {})
#   %rsqrt : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add,), kwargs = {})
#   %mul : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%embedding, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %arg4_1), kwargs = {})
#   return %buf0,%mul_1
triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0 = async_compile.triton('triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2048, 'r0_': 590976}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp14 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32000")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 288*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = tl.full([1, 1], 288.0, tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.full([1, 1], 1e-05, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tmp2 * tmp12
    tmp15 = tmp13 * tmp14
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp15, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/lr/clrwsguab64kwmbadwkec3hlnh6xnnfpouniuz5gqc6a2ojjb7ly.py
# Topologically Sorted Source Nodes: [xq, xq_1, z, unbind, xk, xk_1, z_1, unbind_1, freqs_cos, c, mul_2, neg, rotation, freqs_sin, s, mul_3, add_1, flatten, xq_3, c_1, mul_4, neg_1, rotation_1, s_1, mul_5, add_2, flatten_1, xk_3, xv, xv_1, xv_2, output_1], Original ATen: [aten._unsafe_view, aten.view, aten.unbind, aten.slice, aten.mul, aten.neg, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   add_1 => add_1
#   add_2 => add_2
#   c => view_10
#   c_1 => view_14
#   flatten => view_12
#   flatten_1 => view_16
#   freqs_cos => slice_1
#   freqs_sin => slice_2
#   mul_2 => mul_2
#   mul_3 => mul_3
#   mul_4 => mul_4
#   mul_5 => mul_5
#   neg => neg
#   neg_1 => neg_1
#   output_1 => _scaled_dot_product_efficient_attention
#   rotation => cat, unsqueeze, unsqueeze_1
#   rotation_1 => cat_1, unsqueeze_2, unsqueeze_3
#   s => view_11
#   s_1 => view_15
#   unbind => unbind
#   unbind_1 => unbind_1
#   xk => view_3
#   xk_1 => view_7
#   xk_3 => permute_4
#   xq => view_1
#   xq_1 => view_6
#   xq_3 => permute_3
#   xv => view_5
#   xv_1 => view_8
#   xv_2 => permute_5
#   z => view_9
#   z_1 => view_13
# Graph fragment:
#   %mm : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg2_1 : Tensor "f32[256, 24][24, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[256, 24][24, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %mm_1 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %view_1 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 128, 288]), kwargs = {})
#   %view_6 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_1, [2, 128, 6, 48]), kwargs = {})
#   %view_9 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_6, [2, 128, 6, 24, 2]), kwargs = {})
#   %unbind : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view_9, -1), kwargs = {})
#   %view_3 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2, 128, 288]), kwargs = {})
#   %view_7 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_3, [2, 128, 6, 48]), kwargs = {})
#   %view_13 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%view_7, [2, 128, 6, 24, 2]), kwargs = {})
#   %unbind_1 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view_13, -1), kwargs = {})
#   %slice_1 : Tensor "f32[128, 24][24, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg2_1, 0, 0, 128), kwargs = {})
#   %view_10 : Tensor "f32[1, 128, 1, 24, 1][3072, 24, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [1, 128, 1, 24, 1]), kwargs = {})
#   %mul_2 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_9, %view_10), kwargs = {})
#   %neg : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_1,), kwargs = {})
#   %unsqueeze : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg, 4), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[2, 128, 6, 24, 1][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem, 4), kwargs = {})
#   %cat : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze, %unsqueeze_1], -1), kwargs = {})
#   %slice_2 : Tensor "f32[128, 24][24, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg3_1, 0, 0, 128), kwargs = {})
#   %view_11 : Tensor "f32[1, 128, 1, 24, 1][3072, 24, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_2, [1, 128, 1, 24, 1]), kwargs = {})
#   %mul_3 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat, %view_11), kwargs = {})
#   %add_1 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_2, %mul_3), kwargs = {})
#   %view_12 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_1, [2, 128, 6, 48]), kwargs = {})
#   %permute_3 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1, 3]), kwargs = {})
#   %view_14 : Tensor "f32[1, 128, 1, 24, 1][3072, 24, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [1, 128, 1, 24, 1]), kwargs = {})
#   %mul_4 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_13, %view_14), kwargs = {})
#   %neg_1 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%getitem_3,), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%neg_1, 4), kwargs = {})
#   %unsqueeze_3 : Tensor "f32[2, 128, 6, 24, 1][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%getitem_2, 4), kwargs = {})
#   %cat_1 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_2, %unsqueeze_3], -1), kwargs = {})
#   %view_15 : Tensor "f32[1, 128, 1, 24, 1][3072, 24, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_2, [1, 128, 1, 24, 1]), kwargs = {})
#   %mul_5 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%cat_1, %view_15), kwargs = {})
#   %add_2 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_4, %mul_5), kwargs = {})
#   %view_16 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_2, [2, 128, 6, 48]), kwargs = {})
#   %permute_4 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_16, [0, 2, 1, 3]), kwargs = {})
#   %view_5 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 128, 288]), kwargs = {})
#   %view_8 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 128, 6, 48]), kwargs = {})
#   %permute_5 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_8, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_3, %permute_4, %permute_5, None, False, 0.0, True), kwargs = {})
#   return %buf5,%buf6
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_neg_slice_stack_transpose_unbind_view_1 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_neg_slice_stack_transpose_unbind_view_1', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_neg_slice_stack_transpose_unbind_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 8, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2998272}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_neg_slice_stack_transpose_unbind_view_1(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x4 = xindex
    x0 = (xindex % 48)
    x2 = ((xindex // 288) % 128)
    x5 = xindex // 48
    tmp0 = tl.load(in_ptr0 + (x4), None)
    tmp1 = tl.load(in_ptr1 + (24*x2 + (x0 // 2)), None, eviction_policy='evict_last')
    tmp19 = tl.load(in_ptr2 + (24*x2 + (x0 // 2)), None, eviction_policy='evict_last')
    tmp22 = tl.load(in_ptr3 + (x4), None)
    tmp2 = tmp0 * tmp1
    tmp3 = ((x4 % 2)).to(tl.int32)
    tmp4 = tl.full([1], 0, tl.int64)
    tmp5 = tmp3 >= tmp4
    tmp6 = ((x4 % 2)).to(tl.int64)
    tmp7 = (tmp6).to(tl.int64)
    tmp8 = tl.full([1], 1, tl.int64)
    tmp9 = tmp7 < tmp8
    tmp10 = tl.load(in_ptr0 + (1 + 2*(x0 // 2) + 48*x5), tmp9, eviction_policy='evict_last', other=0.0)
    tmp11 = -tmp10
    tmp12 = tl.full(tmp11.shape, 0.0, tmp11.dtype)
    tmp13 = tl.where(tmp9, tmp11, tmp12)
    tmp14 = tmp3 >= tmp8
    tmp15 = tl.full([1], 2, tl.int64)
    tmp16 = tmp3 < tmp15
    tmp17 = tl.load(in_ptr0 + (2*(x0 // 2) + 48*x5), tmp14, eviction_policy='evict_last', other=0.0)
    tmp18 = tl.where(tmp9, tmp13, tmp17)
    tmp20 = tmp18 * tmp19
    tmp21 = tmp2 + tmp20
    tmp23 = tmp22 * tmp1
    tmp24 = tl.load(in_ptr3 + (1 + 2*(x0 // 2) + 48*x5), tmp9, eviction_policy='evict_last', other=0.0)
    tmp25 = -tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp9, tmp25, tmp26)
    tmp28 = tl.load(in_ptr3 + (2*(x0 // 2) + 48*x5), tmp14, eviction_policy='evict_last', other=0.0)
    tmp29 = tl.where(tmp9, tmp27, tmp28)
    tmp30 = tmp29 * tmp19
    tmp31 = tmp23 + tmp30
    tl.store(out_ptr0 + (x4), tmp21, None)
    tl.store(out_ptr1 + (x4), tmp31, None)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/dh/cdhurazqq7qw6ikj465yt6eqp7kgbn63n4dre7jg6uq4plcv6lud.py
# Topologically Sorted Source Nodes: [h, output_3, h_2, pow_2, mean_1, add_4, rsqrt_1, mul_6, mul_7], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_4 => add_4
#   h => embedding
#   h_2 => add_3
#   mean_1 => mean_1
#   mul_6 => mul_6
#   mul_7 => mul_7
#   output_3 => view_19
#   pow_2 => pow_2
#   rsqrt_1 => rsqrt_1
# Graph fragment:
#   %arg0_1 : Tensor "i64[2, 128][128, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f32[32000, 288][288, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %mm_3 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %buf13 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf13]
#   %arg9_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg9_1]
#   %embedding : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %view_19 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 128, 288]), kwargs = {})
#   %add_3 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_19), kwargs = {})
#   %pow_2 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_3, 2), kwargs = {})
#   %mean_1 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_2, [-1], True), kwargs = {})
#   %add_4 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_1, 1e-05), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_4,), kwargs = {})
#   %mul_6 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_3, %rsqrt_1), kwargs = {})
#   %mul_7 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %arg9_1), kwargs = {})
#   return %buf13,%mul_7
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2048, 'r0_': 885888}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp16 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32000")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 288*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tl.full([1, 1], 288.0, tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tl.full([1, 1], 1e-05, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tmp15 = tmp4 * tmp14
    tmp17 = tmp15 * tmp16
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp17, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/xr/cxrzabhfjkbvktxpchc7hs2lzbyaqnskzxehdcgm6yto6trmiy4w.py
# Topologically Sorted Source Nodes: [linear_4, silu, linear_5, mul_8], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
# Source node to ATen node mapping:
#   linear_4 => view_21
#   linear_5 => view_23
#   mul_8 => mul_8
#   silu => add_5, div, exp, neg_2
# Graph fragment:
#   %mm_4 : Tensor "f32[256, 768][768, 1]cuda:0" = PlaceHolder[target=mm_4]
#   %mm_5 : Tensor "f32[256, 768][768, 1]cuda:0" = PlaceHolder[target=mm_5]
#   %view_21 : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_4, [2, 128, 768]), kwargs = {})
#   %neg_2 : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.neg.default](args = (%view_21,), kwargs = {})
#   %exp : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.exp.default](args = (%neg_2,), kwargs = {})
#   %add_5 : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%exp, 1), kwargs = {})
#   %div : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%view_21, %add_5), kwargs = {})
#   %view_23 : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_5, [2, 128, 768]), kwargs = {})
#   %mul_8 : Tensor "f32[2, 128, 768][98304, 768, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%div, %view_23), kwargs = {})
#   return %mul_8
triton_poi_fused__unsafe_view_mul_silu_3 = async_compile.triton('triton_poi_fused__unsafe_view_mul_silu_3', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_mul_silu_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 3145728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_mul_silu_3(in_out_ptr0, in_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 196608
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_out_ptr0 + (x0), None)
    tmp6 = tl.load(in_ptr0 + (x0), None)
    tmp1 = -tmp0
    tmp2 = libdevice.exp(tmp1)
    tmp3 = tl.full([1], 1.0, tl.float32)
    tmp4 = tmp2 + tmp3
    tmp5 = (tmp0 / tmp4)
    tmp7 = tmp5 * tmp6
    tl.store(in_out_ptr0 + (x0), tmp7, None)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/tf/ctf6cusxkznk6wvyitzga4yumujpjoi2eajhynkkcheqeb6y4bvb.py
# Topologically Sorted Source Nodes: [h, output_3, h_2, linear_6, out, pow_3, mean_2, add_6, rsqrt_2, mul_9, mul_10], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_6 => add_7
#   h => embedding
#   h_2 => add_3
#   linear_6 => view_25
#   mean_2 => mean_2
#   mul_10 => mul_10
#   mul_9 => mul_9
#   out => add_6
#   output_3 => view_19
#   pow_3 => pow_3
#   rsqrt_2 => rsqrt_2
# Graph fragment:
#   %arg0_1 : Tensor "i64[2, 128][128, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f32[32000, 288][288, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %mm_3 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %mm_6 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %buf19 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf19]
#   %arg13_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg13_1]
#   %embedding : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %view_19 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 128, 288]), kwargs = {})
#   %add_3 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_19), kwargs = {})
#   %view_25 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2, 128, 288]), kwargs = {})
#   %add_6 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_25), kwargs = {})
#   %pow_3 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_6, 2), kwargs = {})
#   %mean_2 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_3, [-1], True), kwargs = {})
#   %add_7 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_2, 1e-05), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %mul_9 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_6, %rsqrt_2), kwargs = {})
#   %mul_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_9, %arg13_1), kwargs = {})
#   return %buf19,%mul_10
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2048, 'r0_': 1180800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp18 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32000")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 288*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = tl.full([1, 1], 288.0, tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.full([1, 1], 1e-05, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = libdevice.rsqrt(tmp15)
    tmp17 = tmp6 * tmp16
    tmp19 = tmp17 * tmp18
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/e6/ce6xq23wxfht64hkiguut6hkldpodobztbqwhmbm6p6ccqzbutmh.py
# Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_4, xq_5, reshape, unbind_2, xk_4, xk_5, reshape_1, unbind_3, freqs_cos_1, mul_11, freqs_sin_1, mul_12, xq_out_r, stack_2, mul_13, mul_14, xq_out_i, xq_out, xq_7, mul_15, mul_16, xk_out_r, stack_3, mul_17, mul_18, xk_out_i, xk_out, xk_7, xv_3, xv_4, xv_5, output_7], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
# Source node to ATen node mapping:
#   freqs_cos => slice_1
#   freqs_cos_1 => view_37
#   freqs_sin => slice_2
#   freqs_sin_1 => view_38
#   mul_11 => mul_11
#   mul_12 => mul_12
#   mul_13 => mul_13
#   mul_14 => mul_14
#   mul_15 => mul_15
#   mul_16 => mul_16
#   mul_17 => mul_17
#   mul_18 => mul_18
#   output_7 => _scaled_dot_product_efficient_attention_1
#   reshape => view_35
#   reshape_1 => view_36
#   stack_2 => cat_2, unsqueeze_4, unsqueeze_5
#   stack_3 => cat_3, unsqueeze_6, unsqueeze_7
#   unbind_2 => unbind_2
#   unbind_3 => unbind_3
#   xk_4 => view_29
#   xk_5 => view_33
#   xk_7 => permute_15
#   xk_out => view_40
#   xk_out_i => add_9
#   xk_out_r => sub_1
#   xq_4 => view_27
#   xq_5 => view_32
#   xq_7 => permute_14
#   xq_out => view_39
#   xq_out_i => add_8
#   xq_out_r => sub
#   xv_3 => view_31
#   xv_4 => view_34
#   xv_5 => permute_16
# Graph fragment:
#   %mm_7 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_7]
#   %arg2_1 : Tensor "f32[256, 24][24, 1]cuda:0" = PlaceHolder[target=arg2_1]
#   %arg3_1 : Tensor "f32[256, 24][24, 1]cuda:0" = PlaceHolder[target=arg3_1]
#   %mm_8 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_8]
#   %slice_1 : Tensor "f32[128, 24][24, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg2_1, 0, 0, 128), kwargs = {})
#   %slice_2 : Tensor "f32[128, 24][24, 1]cuda:0"[num_users=7] = call_function[target=torch.ops.aten.slice.Tensor](args = (%arg3_1, 0, 0, 128), kwargs = {})
#   %view_27 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_7, [2, 128, 288]), kwargs = {})
#   %view_32 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_27, [2, 128, 6, 48]), kwargs = {})
#   %view_35 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_32, [2, 128, 6, -1, 2]), kwargs = {})
#   %unbind_2 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view_35, -1), kwargs = {})
#   %view_29 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_8, [2, 128, 288]), kwargs = {})
#   %view_33 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_29, [2, 128, 6, 48]), kwargs = {})
#   %view_36 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_33, [2, 128, 6, -1, 2]), kwargs = {})
#   %unbind_3 : [num_users=2] = call_function[target=torch.ops.aten.unbind.int](args = (%view_36, -1), kwargs = {})
#   %view_37 : Tensor "f32[1, 128, 1, 24][3072, 24, 24, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_1, [1, 128, 1, 24]), kwargs = {})
#   %mul_11 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_8, %view_37), kwargs = {})
#   %view_38 : Tensor "f32[1, 128, 1, 24][3072, 24, 24, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.reshape.default](args = (%slice_2, [1, 128, 1, 24]), kwargs = {})
#   %mul_12 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_9, %view_38), kwargs = {})
#   %sub : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_11, %mul_12), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub, 4), kwargs = {})
#   %mul_13 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_8, %view_38), kwargs = {})
#   %mul_14 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_9, %view_37), kwargs = {})
#   %add_8 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_13, %mul_14), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_8, 4), kwargs = {})
#   %cat_2 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_4, %unsqueeze_5], -1), kwargs = {})
#   %view_39 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_2, [2, 128, 6, 48]), kwargs = {})
#   %permute_14 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_39, [0, 2, 1, 3]), kwargs = {})
#   %mul_15 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_10, %view_37), kwargs = {})
#   %mul_16 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, %view_38), kwargs = {})
#   %sub_1 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_15, %mul_16), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sub_1, 4), kwargs = {})
#   %mul_17 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_10, %view_38), kwargs = {})
#   %mul_18 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_11, %view_37), kwargs = {})
#   %add_9 : Tensor "f32[2, 128, 6, 24][18432, 144, 24, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_17, %mul_18), kwargs = {})
#   %unsqueeze_7 : Tensor "f32[2, 128, 6, 24, 1][18432, 144, 24, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%add_9, 4), kwargs = {})
#   %cat_3 : Tensor "f32[2, 128, 6, 24, 2][36864, 288, 48, 2, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%unsqueeze_6, %unsqueeze_7], -1), kwargs = {})
#   %view_40 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%cat_3, [2, 128, 6, 48]), kwargs = {})
#   %permute_15 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_40, [0, 2, 1, 3]), kwargs = {})
#   %view_31 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_9, [2, 128, 288]), kwargs = {})
#   %view_34 : Tensor "f32[2, 128, 6, 48][36864, 288, 48, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_31, [2, 128, 6, 48]), kwargs = {})
#   %permute_16 : Tensor "f32[2, 6, 128, 48][36864, 48, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_34, [0, 2, 1, 3]), kwargs = {})
#   %_scaled_dot_product_efficient_attention_1 : [num_users=1] = call_function[target=torch.ops.aten._scaled_dot_product_efficient_attention.default](args = (%permute_14, %permute_15, %permute_16, None, False, 0.0, True), kwargs = {})
#   return %buf24,%buf25
triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5 = async_compile.triton('triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 131072}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 12, 'num_store': 2, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2408448}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, out_ptr1, xnumel, XBLOCK : tl.constexpr):
    xnumel = 73728
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x5 = xindex
    x0 = (xindex % 48)
    x4 = xindex // 48
    x2 = ((xindex // 288) % 128)
    tmp0 = ((x5 % 2)).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = ((x5 % 2)).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 1, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (2*(x0 // 2) + 48*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (24*x2 + (x0 // 2)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp9 = tmp7 * tmp8
    tmp10 = tl.load(in_ptr0 + (1 + 2*(x0 // 2) + 48*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp11 = tl.load(in_ptr2 + (24*x2 + (x0 // 2)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp12 = tmp10 * tmp11
    tmp13 = tmp9 - tmp12
    tmp14 = tl.full(tmp13.shape, 0.0, tmp13.dtype)
    tmp15 = tl.where(tmp6, tmp13, tmp14)
    tmp16 = tmp0 >= tmp5
    tmp17 = tl.full([1], 2, tl.int64)
    tmp18 = tmp0 < tmp17
    tmp19 = tl.load(in_ptr0 + (2*(x0 // 2) + 48*x4), tmp16, eviction_policy='evict_last', other=0.0)
    tmp20 = tl.load(in_ptr2 + (24*x2 + (x0 // 2)), tmp16, eviction_policy='evict_last', other=0.0)
    tmp21 = tmp19 * tmp20
    tmp22 = tl.load(in_ptr0 + (1 + 2*(x0 // 2) + 48*x4), tmp16, eviction_policy='evict_last', other=0.0)
    tmp23 = tl.load(in_ptr1 + (24*x2 + (x0 // 2)), tmp16, eviction_policy='evict_last', other=0.0)
    tmp24 = tmp22 * tmp23
    tmp25 = tmp21 + tmp24
    tmp26 = tl.full(tmp25.shape, 0.0, tmp25.dtype)
    tmp27 = tl.where(tmp16, tmp25, tmp26)
    tmp28 = tl.where(tmp6, tmp15, tmp27)
    tmp29 = tl.load(in_ptr3 + (2*(x0 // 2) + 48*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp30 = tmp29 * tmp8
    tmp31 = tl.load(in_ptr3 + (1 + 2*(x0 // 2) + 48*x4), tmp6, eviction_policy='evict_last', other=0.0)
    tmp32 = tmp31 * tmp11
    tmp33 = tmp30 - tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp6, tmp33, tmp34)
    tmp36 = tl.load(in_ptr3 + (2*(x0 // 2) + 48*x4), tmp16, eviction_policy='evict_last', other=0.0)
    tmp37 = tmp36 * tmp20
    tmp38 = tl.load(in_ptr3 + (1 + 2*(x0 // 2) + 48*x4), tmp16, eviction_policy='evict_last', other=0.0)
    tmp39 = tmp38 * tmp23
    tmp40 = tmp37 + tmp39
    tmp41 = tl.full(tmp40.shape, 0.0, tmp40.dtype)
    tmp42 = tl.where(tmp16, tmp40, tmp41)
    tmp43 = tl.where(tmp6, tmp35, tmp42)
    tl.store(out_ptr0 + (x5), tmp28, None)
    tl.store(out_ptr1 + (x5), tmp43, None)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/nu/cnugvrekbnuiteauyucy7yucjlqctzrv5c2kv3xr5wumky3hnyaw.py
# Topologically Sorted Source Nodes: [h, output_3, h_2, linear_6, out, output_9, h_3, pow_4, mean_3, add_10, rsqrt_3, mul_19, mul_20], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_10 => add_11
#   h => embedding
#   h_2 => add_3
#   h_3 => add_10
#   linear_6 => view_25
#   mean_3 => mean_3
#   mul_19 => mul_19
#   mul_20 => mul_20
#   out => add_6
#   output_3 => view_19
#   output_9 => view_43
#   pow_4 => pow_4
#   rsqrt_3 => rsqrt_3
# Graph fragment:
#   %arg0_1 : Tensor "i64[2, 128][128, 1]cuda:0" = PlaceHolder[target=arg0_1]
#   %arg1_1 : Tensor "f32[32000, 288][288, 1]cuda:0" = PlaceHolder[target=arg1_1]
#   %mm_3 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_3]
#   %mm_6 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_6]
#   %mm_10 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_10]
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_10]
#   %buf33 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf33]
#   %arg18_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg18_1]
#   %embedding : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.embedding.default](args = (%arg1_1, %arg0_1), kwargs = {})
#   %view_19 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_3, [2, 128, 288]), kwargs = {})
#   %add_3 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %view_19), kwargs = {})
#   %view_25 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_6, [2, 128, 288]), kwargs = {})
#   %add_6 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_3, %view_25), kwargs = {})
#   %view_43 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_10, [2, 128, 288]), kwargs = {})
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_6, %view_43), kwargs = {})
#   %pow_4 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_10, 2), kwargs = {})
#   %mean_3 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_4, [-1], True), kwargs = {})
#   %add_11 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_3, 1e-05), kwargs = {})
#   %rsqrt_3 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %mul_19 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_10, %rsqrt_3), kwargs = {})
#   %mul_20 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_19, %arg18_1), kwargs = {})
#   return %add_10,%buf33,%mul_20
triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_6 = async_compile.triton('triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_6', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_6', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2048, 'r0_': 2065536}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_6(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    x0 = xindex
    r0_1 = r0_index
    tmp0 = tl.load(in_ptr0 + (x0), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_out_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp20 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 32000)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 32000")
    tmp2 = tl.load(in_ptr1 + (r0_1 + 288*tmp0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = tl.full([1, 1], 288.0, tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tl.full([1, 1], 1e-05, tl.float32)
    tmp17 = tmp15 + tmp16
    tmp18 = libdevice.rsqrt(tmp17)
    tmp19 = tmp8 * tmp18
    tmp21 = tmp19 * tmp20
    tl.store(in_out_ptr0 + (r0_1 + 288*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp21, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/qn/cqne5s2s6iy5pjyjz744arylrlivwwmytymhkhnqy7e4ge2cgqhf.py
# Topologically Sorted Source Nodes: [linear_13, out_1, pow_5, mean_4, add_12, rsqrt_4, mul_22, mul_23], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_12 => add_14
#   linear_13 => view_49
#   mean_4 => mean_4
#   mul_22 => mul_22
#   mul_23 => mul_23
#   out_1 => add_13
#   pow_5 => pow_5
#   rsqrt_4 => rsqrt_4
# Graph fragment:
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_10]
#   %mm_13 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %buf39 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf39]
#   %arg22_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg22_1]
#   %view_49 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [2, 128, 288]), kwargs = {})
#   %add_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_49), kwargs = {})
#   %pow_5 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_13, 2), kwargs = {})
#   %mean_4 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_5, [-1], True), kwargs = {})
#   %add_14 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_4, 1e-05), kwargs = {})
#   %rsqrt_4 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_14,), kwargs = {})
#   %mul_22 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_13, %rsqrt_4), kwargs = {})
#   %mul_23 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, %arg22_1), kwargs = {})
#   return %buf39,%mul_23
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 3, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1180800}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7(in_ptr0, in_ptr1, in_ptr2, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp14 = tl.load(in_ptr2 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tmp8 = tl.full([1, 1], 288.0, tl.float32)
    tmp9 = (tmp7 / tmp8)
    tmp10 = tl.full([1, 1], 1e-05, tl.float32)
    tmp11 = tmp9 + tmp10
    tmp12 = libdevice.rsqrt(tmp11)
    tmp13 = tmp2 * tmp12
    tmp15 = tmp13 * tmp14
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp15, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/s7/cs7xocb5rr4y5tzgsbipwctgpwjlvs245akcukmpt5k6dvmm2h4n.py
# Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, pow_6, mean_5, add_16, rsqrt_5, mul_32, mul_33], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_16 => add_18
#   h_4 => add_17
#   linear_13 => view_49
#   mean_5 => mean_5
#   mul_32 => mul_32
#   mul_33 => mul_33
#   out_1 => add_13
#   output_15 => view_67
#   pow_6 => pow_6
#   rsqrt_5 => rsqrt_5
# Graph fragment:
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_10]
#   %mm_13 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %mm_17 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %buf52 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf52]
#   %arg27_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg27_1]
#   %view_49 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [2, 128, 288]), kwargs = {})
#   %add_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_49), kwargs = {})
#   %view_67 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [2, 128, 288]), kwargs = {})
#   %add_17 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %view_67), kwargs = {})
#   %pow_6 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_17, 2), kwargs = {})
#   %mean_5 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_6, [-1], True), kwargs = {})
#   %add_18 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_5, 1e-05), kwargs = {})
#   %rsqrt_5 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %mul_32 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_17, %rsqrt_5), kwargs = {})
#   %mul_33 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_32, %arg27_1), kwargs = {})
#   return %buf52,%mul_33
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1475712}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp16 = tl.load(in_ptr3 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp5 = tmp4 * tmp4
    tmp6 = tl.broadcast_to(tmp5, [XBLOCK, R0_BLOCK])
    tmp8 = tl.where(r0_mask & xmask, tmp6, 0)
    tmp9 = tl.sum(tmp8, 1)[:, None].to(tl.float32)
    tmp10 = tl.full([1, 1], 288.0, tl.float32)
    tmp11 = (tmp9 / tmp10)
    tmp12 = tl.full([1, 1], 1e-05, tl.float32)
    tmp13 = tmp11 + tmp12
    tmp14 = libdevice.rsqrt(tmp13)
    tmp15 = tmp4 * tmp14
    tmp17 = tmp15 * tmp16
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp17, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/ct/cctnmavy5v3fz4ezft6y6c3hjkf6pxj6haybqqdmyxhiciiqs5em.py
# Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, linear_20, out_2, pow_7, mean_6, add_18, rsqrt_6, mul_35, mul_36], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_18 => add_21
#   h_4 => add_17
#   linear_13 => view_49
#   linear_20 => view_73
#   mean_6 => mean_6
#   mul_35 => mul_35
#   mul_36 => mul_36
#   out_1 => add_13
#   out_2 => add_20
#   output_15 => view_67
#   pow_7 => pow_7
#   rsqrt_6 => rsqrt_6
# Graph fragment:
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_10]
#   %mm_13 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %mm_17 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %mm_20 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_20]
#   %buf58 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf58]
#   %arg31_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg31_1]
#   %view_49 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [2, 128, 288]), kwargs = {})
#   %add_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_49), kwargs = {})
#   %view_67 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [2, 128, 288]), kwargs = {})
#   %add_17 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %view_67), kwargs = {})
#   %view_73 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_20, [2, 128, 288]), kwargs = {})
#   %add_20 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %view_73), kwargs = {})
#   %pow_7 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_20, 2), kwargs = {})
#   %mean_6 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_7, [-1], True), kwargs = {})
#   %add_21 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_6, 1e-05), kwargs = {})
#   %rsqrt_6 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_21,), kwargs = {})
#   %mul_35 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_20, %rsqrt_6), kwargs = {})
#   %mul_36 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_35, %arg31_1), kwargs = {})
#   return %buf58,%mul_36
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 1770624}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr3 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp18 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp7 = tmp6 * tmp6
    tmp8 = tl.broadcast_to(tmp7, [XBLOCK, R0_BLOCK])
    tmp10 = tl.where(r0_mask & xmask, tmp8, 0)
    tmp11 = tl.sum(tmp10, 1)[:, None].to(tl.float32)
    tmp12 = tl.full([1, 1], 288.0, tl.float32)
    tmp13 = (tmp11 / tmp12)
    tmp14 = tl.full([1, 1], 1e-05, tl.float32)
    tmp15 = tmp13 + tmp14
    tmp16 = libdevice.rsqrt(tmp15)
    tmp17 = tmp6 * tmp16
    tmp19 = tmp17 * tmp18
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp19, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/km/ckmnktn6swqskpux6aij2ccvenrhmrualebb2grlnrc4fjzh234s.py
# Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, linear_20, out_2, output_21, h_5, pow_8, mean_7, add_22, rsqrt_7, mul_45, mul_46], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
# Source node to ATen node mapping:
#   add_22 => add_25
#   h_4 => add_17
#   h_5 => add_24
#   linear_13 => view_49
#   linear_20 => view_73
#   mean_7 => mean_7
#   mul_45 => mul_45
#   mul_46 => mul_46
#   out_1 => add_13
#   out_2 => add_20
#   output_15 => view_67
#   output_21 => view_91
#   pow_8 => pow_8
#   rsqrt_7 => rsqrt_7
# Graph fragment:
#   %add_10 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_10]
#   %mm_13 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_13]
#   %mm_17 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_17]
#   %mm_20 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_20]
#   %mm_24 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_24]
#   %add_24 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_24]
#   %buf72 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf72]
#   %arg36_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg36_1]
#   %view_49 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_13, [2, 128, 288]), kwargs = {})
#   %add_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_10, %view_49), kwargs = {})
#   %view_67 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_17, [2, 128, 288]), kwargs = {})
#   %add_17 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_13, %view_67), kwargs = {})
#   %view_73 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_20, [2, 128, 288]), kwargs = {})
#   %add_20 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_17, %view_73), kwargs = {})
#   %view_91 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_24, [2, 128, 288]), kwargs = {})
#   %add_24 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_20, %view_91), kwargs = {})
#   %pow_8 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_24, 2), kwargs = {})
#   %mean_7 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_8, [-1], True), kwargs = {})
#   %add_25 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_7, 1e-05), kwargs = {})
#   %rsqrt_7 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_25,), kwargs = {})
#   %mul_45 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_24, %rsqrt_7), kwargs = {})
#   %mul_46 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_45, %arg36_1), kwargs = {})
#   return %add_24,%buf72,%mul_46
triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 6, 'num_store': 2, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 2655360}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    tmp0 = tl.load(in_out_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp3 = tl.load(in_ptr1 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp5 = tl.load(in_ptr2 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp7 = tl.load(in_ptr3 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp20 = tl.load(in_ptr4 + (r0_1), r0_mask, eviction_policy='evict_last', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp4 = tmp2 + tmp3
    tmp6 = tmp4 + tmp5
    tmp8 = tmp6 + tmp7
    tmp9 = tmp8 * tmp8
    tmp10 = tl.broadcast_to(tmp9, [XBLOCK, R0_BLOCK])
    tmp12 = tl.where(r0_mask & xmask, tmp10, 0)
    tmp13 = tl.sum(tmp12, 1)[:, None].to(tl.float32)
    tmp14 = tl.full([1, 1], 288.0, tl.float32)
    tmp15 = (tmp13 / tmp14)
    tmp16 = tl.full([1, 1], 1e-05, tl.float32)
    tmp17 = tmp15 + tmp16
    tmp18 = libdevice.rsqrt(tmp17)
    tmp19 = tmp8 * tmp18
    tmp21 = tmp19 * tmp20
    tl.store(in_out_ptr0 + (r0_1 + 288*x0), tmp8, r0_mask & xmask)
    tl.store(out_ptr1 + (r0_1 + 288*x0), tmp21, r0_mask & xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/sz/cszgtf64cgoffccn7agm7fvxg7hvxieruouzbmp6emnxcdgyuulz.py
# Topologically Sorted Source Nodes: [linear_41, out_5, pow_13, mean_12], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean]
# Source node to ATen node mapping:
#   linear_41 => view_145
#   mean_12 => mean_12
#   out_5 => add_41
#   pow_13 => pow_13
# Graph fragment:
#   %add_38 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_38]
#   %mm_41 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_41]
#   %view_145 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_41, [2, 128, 288]), kwargs = {})
#   %add_41 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_38, %view_145), kwargs = {})
#   %pow_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_41, 2), kwargs = {})
#   %mean_12 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_13, [-1], True), kwargs = {})
#   return %buf117
triton_per_fused__unsafe_view_add_mean_pow_11 = async_compile.triton('triton_per_fused__unsafe_view_add_mean_pow_11', '''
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
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_mean_pow_11', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 2, 'num_store': 1, 'num_reduction': 1, 'autotune_hints': (), 'tiling_scores': {'x': 2048, 'r0_': 589824}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_mean_pow_11(in_ptr0, in_ptr1, out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 256
    r0_numel = 288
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
    tmp0 = tl.load(in_ptr0 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp1 = tl.load(in_ptr1 + (r0_1 + 288*x0), r0_mask & xmask, eviction_policy='evict_first', other=0.0)
    tmp2 = tmp0 + tmp1
    tmp3 = tmp2 * tmp2
    tmp4 = tl.broadcast_to(tmp3, [XBLOCK, R0_BLOCK])
    tmp6 = tl.where(r0_mask & xmask, tmp4, 0)
    tmp7 = tl.sum(tmp6, 1)[:, None].to(tl.float32)
    tl.store(out_ptr0 + (x0), tmp7, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/followup/rope/cache/tmpr8bv_6st/gx/cgxkzfecpinona55em2zxns2vpd62ojncjqrzpz6dlmxq4r3doci.py
# Topologically Sorted Source Nodes: [linear_41, out_5, pow_13, mean_12, add_36, rsqrt_12, mul_74, h_8, getitem_26], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.lift_fresh, aten.index]
# Source node to ATen node mapping:
#   add_36 => add_42
#   getitem_26 => full_default, index
#   h_8 => mul_75
#   linear_41 => view_145
#   mean_12 => mean_12
#   mul_74 => mul_74
#   out_5 => add_41
#   pow_13 => pow_13
#   rsqrt_12 => rsqrt_12
# Graph fragment:
#   %add_38 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0" = PlaceHolder[target=add_38]
#   %mm_41 : Tensor "f32[256, 288][288, 1]cuda:0" = PlaceHolder[target=mm_41]
#   %buf117 : Tensor "f32[2, 128, 1][128, 1, 256]cuda:0" = PlaceHolder[target=buf117]
#   %arg58_1 : Tensor "f32[288][1]cuda:0" = PlaceHolder[target=arg58_1]
#   %view_145 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_41, [2, 128, 288]), kwargs = {})
#   %add_41 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add_38, %view_145), kwargs = {})
#   %pow_13 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.pow.Tensor_Scalar](args = (%add_41, 2), kwargs = {})
#   %mean_12 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mean.dim](args = (%pow_13, [-1], True), kwargs = {})
#   %add_42 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mean_12, 1e-05), kwargs = {})
#   %rsqrt_12 : Tensor "f32[2, 128, 1][128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_42,), kwargs = {})
#   %mul_74 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%add_41, %rsqrt_12), kwargs = {})
#   %mul_75 : Tensor "f32[2, 128, 288][36864, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_74, %arg58_1), kwargs = {})
#   %full_default : Tensor "i64[1][1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([1], -1), kwargs = {dtype: torch.int64, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %index : Tensor "f32[2, 1, 288][288, 288, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%mul_75, [None, %full_default]), kwargs = {})
#   return %index
triton_poi_fused__unsafe_view_add_index_lift_fresh_mean_mul_pow_rsqrt_12 = async_compile.triton('triton_poi_fused__unsafe_view_add_index_lift_fresh_mean_mul_pow_rsqrt_12', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 1024}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_add_index_lift_fresh_mean_mul_pow_rsqrt_12', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 4, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 10368}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_add_index_lift_fresh_mean_mul_pow_rsqrt_12(in_ptr0, in_ptr1, in_ptr2, in_ptr3, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 576
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = (xindex % 288)
    x1 = xindex // 288
    x2 = xindex
    tmp0 = tl.load(in_ptr0 + (36576 + x0 + 36864*x1), xmask)
    tmp1 = tl.load(in_ptr1 + (36576 + x0 + 36864*x1), xmask)
    tmp3 = tl.load(in_ptr2 + (127 + 128*x1), xmask, eviction_policy='evict_last')
    tmp10 = tl.load(in_ptr3 + (x0), xmask, eviction_policy='evict_last')
    tmp2 = tmp0 + tmp1
    tmp4 = tl.full([1], 288.0, tl.float32)
    tmp5 = (tmp3 / tmp4)
    tmp6 = tl.full([1], 1e-05, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = libdevice.rsqrt(tmp7)
    tmp9 = tmp2 * tmp8
    tmp11 = tmp9 * tmp10
    tl.store(out_ptr0 + (x2), tmp11, xmask)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg1_1, arg4_1), ((2, 128), (32000, 288), (288, )), ((128, 1), (288, 1), (1, )), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf1 = empty_strided_cuda((2, 128, 288), (36864, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [h, pow_1, mean, add, rsqrt, mul, mul_1], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_mean_mul_pow_rsqrt_0.run(arg0_1, arg1_1, arg4_1, buf1, 256, 288, stream=raw_stream0)
            del arg4_1
            assert_size_stride(arg5_1, (288, 288), (288, 1), 'input')
            buf2 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [h, pow_1, mean, add, rsqrt, mul, mul_1, xq], Original ATen: [aten.embedding, aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf1, (256, 288), (288, 1), 0), reinterpret_tensor(arg5_1, (288, 288), (1, 288), 0), out=buf2)
            del arg5_1
            assert_size_stride(arg6_1, (288, 288), (288, 1), 'input')
            buf3 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf1, (256, 288), (288, 1), 0), reinterpret_tensor(arg6_1, (288, 288), (1, 288), 0), out=buf3)
            del arg6_1
            assert_size_stride(arg7_1, (288, 288), (288, 1), 'input')
            buf4 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf1, (256, 288), (288, 1), 0), reinterpret_tensor(arg7_1, (288, 288), (1, 288), 0), out=buf4)
            del arg7_1
            assert_size_stride_grouped((arg2_1, arg3_1), ((256, 24), (256, 24)), ((24, 1), (24, 1)), 'input')
            buf5 = reinterpret_tensor(buf1, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf1  # reuse
            buf6 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xq, xq_1, z, unbind, xk, xk_1, z_1, unbind_1, freqs_cos, c, mul_2, neg, rotation, freqs_sin, s, mul_3, add_1, flatten, xq_3, c_1, mul_4, neg_1, rotation_1, s_1, mul_5, add_2, flatten_1, xk_3, xv, xv_1, xv_2, output_1], Original ATen: [aten._unsafe_view, aten.view, aten.unbind, aten.slice, aten.mul, aten.neg, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_neg_slice_stack_transpose_unbind_view_1.run(buf2, arg2_1, arg3_1, buf3, buf5, buf6, 73728, stream=raw_stream0)
            del buf2
            del buf3
            # Topologically Sorted Source Nodes: [xq, xq_1, z, unbind, xk, xk_1, z_1, unbind_1, freqs_cos, c, mul_2, neg, rotation, freqs_sin, s, mul_3, add_1, flatten, xq_3, c_1, mul_4, neg_1, rotation_1, s_1, mul_5, add_2, flatten_1, xk_3, xv, xv_1, xv_2, output_1], Original ATen: [aten._unsafe_view, aten.view, aten.unbind, aten.slice, aten.mul, aten.neg, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf5, buf6, reinterpret_tensor(buf4, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf4
            buf8 = buf7[0]
            assert_tensor_metadata(buf8, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf8, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf7
            assert_size_stride(arg8_1, (288, 288), (288, 1), 'input')
            buf12 = reinterpret_tensor(buf6, (256, 288), (288, 1), 0); del buf6  # reuse
            # Topologically Sorted Source Nodes: [transpose_3, output_2, output_3], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf8, (256, 288), (288, 1), 0), reinterpret_tensor(arg8_1, (288, 288), (1, 288), 0), out=buf12)
            del arg8_1
            assert_size_stride(arg9_1, (288, ), (1, ), 'input')
            buf14 = reinterpret_tensor(buf8, (2, 128, 288), (36864, 288, 1), 0); del buf8  # reuse
            # Topologically Sorted Source Nodes: [h, output_3, h_2, pow_2, mean_1, add_4, rsqrt_1, mul_6, mul_7], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_2.run(arg0_1, arg1_1, buf12, arg9_1, buf14, 256, 288, stream=raw_stream0)
            del arg9_1
            assert_size_stride(arg10_1, (768, 288), (288, 1), 'input')
            buf15 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_4], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf14, (256, 288), (288, 1), 0), reinterpret_tensor(arg10_1, (288, 768), (1, 288), 0), out=buf15)
            del arg10_1
            assert_size_stride(arg11_1, (768, 288), (288, 1), 'input')
            buf16 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_5], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf14, (256, 288), (288, 1), 0), reinterpret_tensor(arg11_1, (288, 768), (1, 288), 0), out=buf16)
            del arg11_1
            buf17 = reinterpret_tensor(buf15, (2, 128, 768), (98304, 768, 1), 0); del buf15  # reuse
            # Topologically Sorted Source Nodes: [linear_4, silu, linear_5, mul_8], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf17, buf16, 196608, stream=raw_stream0)
            del buf16
            assert_size_stride(arg12_1, (288, 768), (768, 1), 'input')
            buf18 = reinterpret_tensor(buf14, (256, 288), (288, 1), 0); del buf14  # reuse
            # Topologically Sorted Source Nodes: [linear_4, silu, linear_5, mul_8, linear_6], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf17, (256, 768), (768, 1), 0), reinterpret_tensor(arg12_1, (768, 288), (1, 768), 0), out=buf18)
            del arg12_1
            assert_size_stride(arg13_1, (288, ), (1, ), 'input')
            buf20 = reinterpret_tensor(buf5, (2, 128, 288), (36864, 288, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [h, output_3, h_2, linear_6, out, pow_3, mean_2, add_6, rsqrt_2, mul_9, mul_10], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_4.run(arg0_1, arg1_1, buf12, buf18, arg13_1, buf20, 256, 288, stream=raw_stream0)
            del arg13_1
            assert_size_stride(arg14_1, (288, 288), (288, 1), 'input')
            buf21 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xq_4], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf20, (256, 288), (288, 1), 0), reinterpret_tensor(arg14_1, (288, 288), (1, 288), 0), out=buf21)
            del arg14_1
            assert_size_stride(arg15_1, (288, 288), (288, 1), 'input')
            buf22 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk_4], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf20, (256, 288), (288, 1), 0), reinterpret_tensor(arg15_1, (288, 288), (1, 288), 0), out=buf22)
            del arg15_1
            assert_size_stride(arg16_1, (288, 288), (288, 1), 'input')
            buf23 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv_3], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf20, (256, 288), (288, 1), 0), reinterpret_tensor(arg16_1, (288, 288), (1, 288), 0), out=buf23)
            del arg16_1
            buf24 = reinterpret_tensor(buf20, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf20  # reuse
            buf25 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_4, xq_5, reshape, unbind_2, xk_4, xk_5, reshape_1, unbind_3, freqs_cos_1, mul_11, freqs_sin_1, mul_12, xq_out_r, stack_2, mul_13, mul_14, xq_out_i, xq_out, xq_7, mul_15, mul_16, xk_out_r, stack_3, mul_17, mul_18, xk_out_i, xk_out, xk_7, xv_3, xv_4, xv_5, output_7], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5.run(buf21, arg2_1, arg3_1, buf22, buf24, buf25, 73728, stream=raw_stream0)
            del buf21
            del buf22
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_4, xq_5, reshape, unbind_2, xk_4, xk_5, reshape_1, unbind_3, freqs_cos_1, mul_11, freqs_sin_1, mul_12, xq_out_r, stack_2, mul_13, mul_14, xq_out_i, xq_out, xq_7, mul_15, mul_16, xk_out_r, stack_3, mul_17, mul_18, xk_out_i, xk_out, xk_7, xv_3, xv_4, xv_5, output_7], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf26 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf24, buf25, reinterpret_tensor(buf23, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf23
            del buf24
            buf27 = buf26[0]
            assert_tensor_metadata(buf27, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf27, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf26
            assert_size_stride(arg17_1, (288, 288), (288, 1), 'input')
            buf31 = reinterpret_tensor(buf25, (256, 288), (288, 1), 0); del buf25  # reuse
            # Topologically Sorted Source Nodes: [transpose_7, output_8, output_9], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf27, (256, 288), (288, 1), 0), reinterpret_tensor(arg17_1, (288, 288), (1, 288), 0), out=buf31)
            del arg17_1
            assert_size_stride(arg18_1, (288, ), (1, ), 'input')
            buf32 = reinterpret_tensor(buf12, (2, 128, 288), (36864, 288, 1), 0); del buf12  # reuse
            buf34 = reinterpret_tensor(buf27, (2, 128, 288), (36864, 288, 1), 0); del buf27  # reuse
            # Topologically Sorted Source Nodes: [h, output_3, h_2, linear_6, out, output_9, h_3, pow_4, mean_3, add_10, rsqrt_3, mul_19, mul_20], Original ATen: [aten.embedding, aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_embedding_mean_mul_pow_rsqrt_6.run(buf32, arg0_1, arg1_1, buf18, buf31, arg18_1, buf34, 256, 288, stream=raw_stream0)
            del arg0_1
            del arg18_1
            del buf18
            assert_size_stride(arg19_1, (768, 288), (288, 1), 'input')
            buf35 = reinterpret_tensor(buf17, (256, 768), (768, 1), 0); del buf17  # reuse
            # Topologically Sorted Source Nodes: [pow_4, mean_3, add_10, rsqrt_3, mul_19, mul_20, linear_11], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf34, (256, 288), (288, 1), 0), reinterpret_tensor(arg19_1, (288, 768), (1, 288), 0), out=buf35)
            del arg19_1
            assert_size_stride(arg20_1, (768, 288), (288, 1), 'input')
            buf36 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_12], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf34, (256, 288), (288, 1), 0), reinterpret_tensor(arg20_1, (288, 768), (1, 288), 0), out=buf36)
            del arg20_1
            buf37 = reinterpret_tensor(buf35, (2, 128, 768), (98304, 768, 1), 0); del buf35  # reuse
            # Topologically Sorted Source Nodes: [linear_11, silu_1, linear_12, mul_21], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf37, buf36, 196608, stream=raw_stream0)
            del buf36
            assert_size_stride(arg21_1, (288, 768), (768, 1), 'input')
            buf38 = reinterpret_tensor(buf34, (256, 288), (288, 1), 0); del buf34  # reuse
            # Topologically Sorted Source Nodes: [linear_11, silu_1, linear_12, mul_21, linear_13], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf37, (256, 768), (768, 1), 0), reinterpret_tensor(arg21_1, (768, 288), (1, 768), 0), out=buf38)
            del arg21_1
            assert_size_stride(arg22_1, (288, ), (1, ), 'input')
            buf40 = reinterpret_tensor(buf31, (2, 128, 288), (36864, 288, 1), 0); del buf31  # reuse
            # Topologically Sorted Source Nodes: [linear_13, out_1, pow_5, mean_4, add_12, rsqrt_4, mul_22, mul_23], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7.run(buf32, buf38, arg22_1, buf40, 256, 288, stream=raw_stream0)
            del arg22_1
            assert_size_stride(arg23_1, (288, 288), (288, 1), 'input')
            buf41 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_13, out_1, pow_5, mean_4, add_12, rsqrt_4, mul_22, mul_23, xq_8], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf40, (256, 288), (288, 1), 0), reinterpret_tensor(arg23_1, (288, 288), (1, 288), 0), out=buf41)
            del arg23_1
            assert_size_stride(arg24_1, (288, 288), (288, 1), 'input')
            buf42 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk_8], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf40, (256, 288), (288, 1), 0), reinterpret_tensor(arg24_1, (288, 288), (1, 288), 0), out=buf42)
            del arg24_1
            assert_size_stride(arg25_1, (288, 288), (288, 1), 'input')
            buf43 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv_6], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf40, (256, 288), (288, 1), 0), reinterpret_tensor(arg25_1, (288, 288), (1, 288), 0), out=buf43)
            del arg25_1
            buf44 = reinterpret_tensor(buf40, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf40  # reuse
            buf45 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_8, xq_9, reshape_2, unbind_4, xk_8, xk_9, reshape_3, unbind_5, freqs_cos_2, mul_24, freqs_sin_2, mul_25, xq_out_r_1, stack_4, mul_26, mul_27, xq_out_i_1, xq_out_1, xq_11, mul_28, mul_29, xk_out_r_1, stack_5, mul_30, mul_31, xk_out_i_1, xk_out_1, xk_11, xv_6, xv_7, xv_8, output_13], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5.run(buf41, arg2_1, arg3_1, buf42, buf44, buf45, 73728, stream=raw_stream0)
            del buf41
            del buf42
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_8, xq_9, reshape_2, unbind_4, xk_8, xk_9, reshape_3, unbind_5, freqs_cos_2, mul_24, freqs_sin_2, mul_25, xq_out_r_1, stack_4, mul_26, mul_27, xq_out_i_1, xq_out_1, xq_11, mul_28, mul_29, xk_out_r_1, stack_5, mul_30, mul_31, xk_out_i_1, xk_out_1, xk_11, xv_6, xv_7, xv_8, output_13], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf46 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf44, buf45, reinterpret_tensor(buf43, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf43
            del buf44
            buf47 = buf46[0]
            assert_tensor_metadata(buf47, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf47, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf46
            assert_size_stride(arg26_1, (288, 288), (288, 1), 'input')
            buf51 = reinterpret_tensor(buf45, (256, 288), (288, 1), 0); del buf45  # reuse
            # Topologically Sorted Source Nodes: [transpose_11, output_14, output_15], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf47, (256, 288), (288, 1), 0), reinterpret_tensor(arg26_1, (288, 288), (1, 288), 0), out=buf51)
            del arg26_1
            assert_size_stride(arg27_1, (288, ), (1, ), 'input')
            buf53 = reinterpret_tensor(buf47, (2, 128, 288), (36864, 288, 1), 0); del buf47  # reuse
            # Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, pow_6, mean_5, add_16, rsqrt_5, mul_32, mul_33], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8.run(buf32, buf38, buf51, arg27_1, buf53, 256, 288, stream=raw_stream0)
            del arg27_1
            assert_size_stride(arg28_1, (768, 288), (288, 1), 'input')
            buf54 = reinterpret_tensor(buf37, (256, 768), (768, 1), 0); del buf37  # reuse
            # Topologically Sorted Source Nodes: [linear_18], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf53, (256, 288), (288, 1), 0), reinterpret_tensor(arg28_1, (288, 768), (1, 288), 0), out=buf54)
            del arg28_1
            assert_size_stride(arg29_1, (768, 288), (288, 1), 'input')
            buf55 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_19], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf53, (256, 288), (288, 1), 0), reinterpret_tensor(arg29_1, (288, 768), (1, 288), 0), out=buf55)
            del arg29_1
            del buf53
            buf56 = reinterpret_tensor(buf54, (2, 128, 768), (98304, 768, 1), 0); del buf54  # reuse
            # Topologically Sorted Source Nodes: [linear_18, silu_2, linear_19, mul_34], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf56, buf55, 196608, stream=raw_stream0)
            del buf55
            assert_size_stride(arg30_1, (288, 768), (768, 1), 'input')
            buf57 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_18, silu_2, linear_19, mul_34, linear_20], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf56, (256, 768), (768, 1), 0), reinterpret_tensor(arg30_1, (768, 288), (1, 768), 0), out=buf57)
            del arg30_1
            del buf56
            assert_size_stride(arg31_1, (288, ), (1, ), 'input')
            buf59 = empty_strided_cuda((2, 128, 288), (36864, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, linear_20, out_2, pow_7, mean_6, add_18, rsqrt_6, mul_35, mul_36], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9.run(buf32, buf38, buf51, buf57, arg31_1, buf59, 256, 288, stream=raw_stream0)
            del arg31_1
            assert_size_stride(arg32_1, (288, 288), (288, 1), 'input')
            buf60 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xq_12], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf59, (256, 288), (288, 1), 0), reinterpret_tensor(arg32_1, (288, 288), (1, 288), 0), out=buf60)
            del arg32_1
            assert_size_stride(arg33_1, (288, 288), (288, 1), 'input')
            buf61 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk_12], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf59, (256, 288), (288, 1), 0), reinterpret_tensor(arg33_1, (288, 288), (1, 288), 0), out=buf61)
            del arg33_1
            assert_size_stride(arg34_1, (288, 288), (288, 1), 'input')
            buf62 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv_9], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf59, (256, 288), (288, 1), 0), reinterpret_tensor(arg34_1, (288, 288), (1, 288), 0), out=buf62)
            del arg34_1
            buf63 = reinterpret_tensor(buf59, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf59  # reuse
            buf64 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_12, xq_13, reshape_4, unbind_6, xk_12, xk_13, reshape_5, unbind_7, freqs_cos_3, mul_37, freqs_sin_3, mul_38, xq_out_r_2, stack_6, mul_39, mul_40, xq_out_i_2, xq_out_2, xq_15, mul_41, mul_42, xk_out_r_2, stack_7, mul_43, mul_44, xk_out_i_2, xk_out_2, xk_15, xv_9, xv_10, xv_11, output_19], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5.run(buf60, arg2_1, arg3_1, buf61, buf63, buf64, 73728, stream=raw_stream0)
            del buf60
            del buf61
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_12, xq_13, reshape_4, unbind_6, xk_12, xk_13, reshape_5, unbind_7, freqs_cos_3, mul_37, freqs_sin_3, mul_38, xq_out_r_2, stack_6, mul_39, mul_40, xq_out_i_2, xq_out_2, xq_15, mul_41, mul_42, xk_out_r_2, stack_7, mul_43, mul_44, xk_out_i_2, xk_out_2, xk_15, xv_9, xv_10, xv_11, output_19], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf65 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf63, buf64, reinterpret_tensor(buf62, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf62
            del buf63
            buf66 = buf65[0]
            assert_tensor_metadata(buf66, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf66, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf65
            assert_size_stride(arg35_1, (288, 288), (288, 1), 'input')
            buf70 = reinterpret_tensor(buf64, (256, 288), (288, 1), 0); del buf64  # reuse
            # Topologically Sorted Source Nodes: [transpose_15, output_20, output_21], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf66, (256, 288), (288, 1), 0), reinterpret_tensor(arg35_1, (288, 288), (1, 288), 0), out=buf70)
            del arg35_1
            assert_size_stride(arg36_1, (288, ), (1, ), 'input')
            buf71 = buf32; del buf32  # reuse
            buf73 = reinterpret_tensor(buf66, (2, 128, 288), (36864, 288, 1), 0); del buf66  # reuse
            # Topologically Sorted Source Nodes: [linear_13, out_1, output_15, h_4, linear_20, out_2, output_21, h_5, pow_8, mean_7, add_22, rsqrt_7, mul_45, mul_46], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10.run(buf71, buf38, buf51, buf57, buf70, arg36_1, buf73, 256, 288, stream=raw_stream0)
            del arg36_1
            del buf38
            del buf51
            del buf57
            assert_size_stride(arg37_1, (768, 288), (288, 1), 'input')
            buf74 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pow_8, mean_7, add_22, rsqrt_7, mul_45, mul_46, linear_25], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf73, (256, 288), (288, 1), 0), reinterpret_tensor(arg37_1, (288, 768), (1, 288), 0), out=buf74)
            del arg37_1
            assert_size_stride(arg38_1, (768, 288), (288, 1), 'input')
            buf75 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_26], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf73, (256, 288), (288, 1), 0), reinterpret_tensor(arg38_1, (288, 768), (1, 288), 0), out=buf75)
            del arg38_1
            buf76 = reinterpret_tensor(buf74, (2, 128, 768), (98304, 768, 1), 0); del buf74  # reuse
            # Topologically Sorted Source Nodes: [linear_25, silu_3, linear_26, mul_47], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf76, buf75, 196608, stream=raw_stream0)
            del buf75
            assert_size_stride(arg39_1, (288, 768), (768, 1), 'input')
            buf77 = reinterpret_tensor(buf73, (256, 288), (288, 1), 0); del buf73  # reuse
            # Topologically Sorted Source Nodes: [linear_25, silu_3, linear_26, mul_47, linear_27], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf76, (256, 768), (768, 1), 0), reinterpret_tensor(arg39_1, (768, 288), (1, 768), 0), out=buf77)
            del arg39_1
            assert_size_stride(arg40_1, (288, ), (1, ), 'input')
            buf79 = reinterpret_tensor(buf70, (2, 128, 288), (36864, 288, 1), 0); del buf70  # reuse
            # Topologically Sorted Source Nodes: [linear_27, out_3, pow_9, mean_8, add_24, rsqrt_8, mul_48, mul_49], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_7.run(buf71, buf77, arg40_1, buf79, 256, 288, stream=raw_stream0)
            del arg40_1
            assert_size_stride(arg41_1, (288, 288), (288, 1), 'input')
            buf80 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_27, out_3, pow_9, mean_8, add_24, rsqrt_8, mul_48, mul_49, xq_16], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf79, (256, 288), (288, 1), 0), reinterpret_tensor(arg41_1, (288, 288), (1, 288), 0), out=buf80)
            del arg41_1
            assert_size_stride(arg42_1, (288, 288), (288, 1), 'input')
            buf81 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk_16], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf79, (256, 288), (288, 1), 0), reinterpret_tensor(arg42_1, (288, 288), (1, 288), 0), out=buf81)
            del arg42_1
            assert_size_stride(arg43_1, (288, 288), (288, 1), 'input')
            buf82 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv_12], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf79, (256, 288), (288, 1), 0), reinterpret_tensor(arg43_1, (288, 288), (1, 288), 0), out=buf82)
            del arg43_1
            buf83 = reinterpret_tensor(buf79, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf79  # reuse
            buf84 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_16, xq_17, reshape_6, unbind_8, xk_16, xk_17, reshape_7, unbind_9, freqs_cos_4, mul_50, freqs_sin_4, mul_51, xq_out_r_3, stack_8, mul_52, mul_53, xq_out_i_3, xq_out_3, xq_19, mul_54, mul_55, xk_out_r_3, stack_9, mul_56, mul_57, xk_out_i_3, xk_out_3, xk_19, xv_12, xv_13, xv_14, output_25], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5.run(buf80, arg2_1, arg3_1, buf81, buf83, buf84, 73728, stream=raw_stream0)
            del buf80
            del buf81
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_16, xq_17, reshape_6, unbind_8, xk_16, xk_17, reshape_7, unbind_9, freqs_cos_4, mul_50, freqs_sin_4, mul_51, xq_out_r_3, stack_8, mul_52, mul_53, xq_out_i_3, xq_out_3, xq_19, mul_54, mul_55, xk_out_r_3, stack_9, mul_56, mul_57, xk_out_i_3, xk_out_3, xk_19, xv_12, xv_13, xv_14, output_25], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf85 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf83, buf84, reinterpret_tensor(buf82, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf82
            del buf83
            buf86 = buf85[0]
            assert_tensor_metadata(buf86, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf86, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf85
            assert_size_stride(arg44_1, (288, 288), (288, 1), 'input')
            buf90 = reinterpret_tensor(buf84, (256, 288), (288, 1), 0); del buf84  # reuse
            # Topologically Sorted Source Nodes: [transpose_19, output_26, output_27], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf86, (256, 288), (288, 1), 0), reinterpret_tensor(arg44_1, (288, 288), (1, 288), 0), out=buf90)
            del arg44_1
            assert_size_stride(arg45_1, (288, ), (1, ), 'input')
            buf92 = reinterpret_tensor(buf86, (2, 128, 288), (36864, 288, 1), 0); del buf86  # reuse
            # Topologically Sorted Source Nodes: [linear_27, out_3, output_27, h_6, pow_10, mean_9, add_28, rsqrt_9, mul_58, mul_59], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_8.run(buf71, buf77, buf90, arg45_1, buf92, 256, 288, stream=raw_stream0)
            del arg45_1
            assert_size_stride(arg46_1, (768, 288), (288, 1), 'input')
            buf93 = reinterpret_tensor(buf76, (256, 768), (768, 1), 0); del buf76  # reuse
            # Topologically Sorted Source Nodes: [linear_32], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf92, (256, 288), (288, 1), 0), reinterpret_tensor(arg46_1, (288, 768), (1, 288), 0), out=buf93)
            del arg46_1
            assert_size_stride(arg47_1, (768, 288), (288, 1), 'input')
            buf94 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_33], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf92, (256, 288), (288, 1), 0), reinterpret_tensor(arg47_1, (288, 768), (1, 288), 0), out=buf94)
            del arg47_1
            del buf92
            buf95 = reinterpret_tensor(buf93, (2, 128, 768), (98304, 768, 1), 0); del buf93  # reuse
            # Topologically Sorted Source Nodes: [linear_32, silu_4, linear_33, mul_60], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf95, buf94, 196608, stream=raw_stream0)
            del buf94
            assert_size_stride(arg48_1, (288, 768), (768, 1), 'input')
            buf96 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_32, silu_4, linear_33, mul_60, linear_34], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf95, (256, 768), (768, 1), 0), reinterpret_tensor(arg48_1, (768, 288), (1, 768), 0), out=buf96)
            del arg48_1
            del buf95
            assert_size_stride(arg49_1, (288, ), (1, ), 'input')
            buf98 = empty_strided_cuda((2, 128, 288), (36864, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_27, out_3, output_27, h_6, linear_34, out_4, pow_11, mean_10, add_30, rsqrt_10, mul_61, mul_62], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_9.run(buf71, buf77, buf90, buf96, arg49_1, buf98, 256, 288, stream=raw_stream0)
            del arg49_1
            assert_size_stride(arg50_1, (288, 288), (288, 1), 'input')
            buf99 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xq_20], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf98, (256, 288), (288, 1), 0), reinterpret_tensor(arg50_1, (288, 288), (1, 288), 0), out=buf99)
            del arg50_1
            assert_size_stride(arg51_1, (288, 288), (288, 1), 'input')
            buf100 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xk_20], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf98, (256, 288), (288, 1), 0), reinterpret_tensor(arg51_1, (288, 288), (1, 288), 0), out=buf100)
            del arg51_1
            assert_size_stride(arg52_1, (288, 288), (288, 1), 'input')
            buf101 = empty_strided_cuda((256, 288), (288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [xv_15], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf98, (256, 288), (288, 1), 0), reinterpret_tensor(arg52_1, (288, 288), (1, 288), 0), out=buf101)
            del arg52_1
            buf102 = reinterpret_tensor(buf98, (2, 6, 128, 48), (36864, 48, 288, 1), 0); del buf98  # reuse
            buf103 = empty_strided_cuda((2, 6, 128, 48), (36864, 48, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_20, xq_21, reshape_8, unbind_10, xk_20, xk_21, reshape_9, unbind_11, freqs_cos_5, mul_63, freqs_sin_5, mul_64, xq_out_r_4, stack_10, mul_65, mul_66, xq_out_i_4, xq_out_4, xq_23, mul_67, mul_68, xk_out_r_4, stack_11, mul_69, mul_70, xk_out_i_4, xk_out_4, xk_23, xv_15, xv_16, xv_17, output_31], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__scaled_dot_product_efficient_attention__unsafe_view_add_mul_slice_stack_sub_transpose_unbind_view_5.run(buf99, arg2_1, arg3_1, buf100, buf102, buf103, 73728, stream=raw_stream0)
            del arg2_1
            del arg3_1
            del buf100
            del buf99
            # Topologically Sorted Source Nodes: [freqs_cos, freqs_sin, xq_20, xq_21, reshape_8, unbind_10, xk_20, xk_21, reshape_9, unbind_11, freqs_cos_5, mul_63, freqs_sin_5, mul_64, xq_out_r_4, stack_10, mul_65, mul_66, xq_out_i_4, xq_out_4, xq_23, mul_67, mul_68, xk_out_r_4, stack_11, mul_69, mul_70, xk_out_i_4, xk_out_4, xk_23, xv_15, xv_16, xv_17, output_31], Original ATen: [aten.slice, aten._unsafe_view, aten.view, aten.unbind, aten.mul, aten.sub, aten.stack, aten.add, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf104 = torch.ops.aten._scaled_dot_product_efficient_attention.default(buf102, buf103, reinterpret_tensor(buf101, (2, 6, 128, 48), (36864, 48, 288, 1), 0), None, False, 0.0, True)
            del buf101
            del buf102
            buf105 = buf104[0]
            assert_tensor_metadata(buf105, (2, 6, 128, 48), (36864, 48, 288, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf105, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf104
            assert_size_stride(arg53_1, (288, 288), (288, 1), 'input')
            buf109 = reinterpret_tensor(buf103, (256, 288), (288, 1), 0); del buf103  # reuse
            # Topologically Sorted Source Nodes: [transpose_23, output_32, output_33], Original ATen: [aten.transpose, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf105, (256, 288), (288, 1), 0), reinterpret_tensor(arg53_1, (288, 288), (1, 288), 0), out=buf109)
            del arg53_1
            assert_size_stride(arg54_1, (288, ), (1, ), 'input')
            buf110 = buf71; del buf71  # reuse
            buf112 = reinterpret_tensor(buf105, (2, 128, 288), (36864, 288, 1), 0); del buf105  # reuse
            # Topologically Sorted Source Nodes: [linear_27, out_3, output_27, h_6, linear_34, out_4, output_33, h_7, pow_12, mean_11, add_34, rsqrt_11, mul_71, mul_72], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_mul_pow_rsqrt_10.run(buf110, buf77, buf90, buf96, buf109, arg54_1, buf112, 256, 288, stream=raw_stream0)
            del arg54_1
            del buf109
            del buf77
            del buf90
            del buf96
            assert_size_stride(arg55_1, (768, 288), (288, 1), 'input')
            buf113 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [pow_12, mean_11, add_34, rsqrt_11, mul_71, mul_72, linear_39], Original ATen: [aten.pow, aten.mean, aten.add, aten.rsqrt, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf112, (256, 288), (288, 1), 0), reinterpret_tensor(arg55_1, (288, 768), (1, 288), 0), out=buf113)
            del arg55_1
            assert_size_stride(arg56_1, (768, 288), (288, 1), 'input')
            buf114 = empty_strided_cuda((256, 768), (768, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_40], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf112, (256, 288), (288, 1), 0), reinterpret_tensor(arg56_1, (288, 768), (1, 288), 0), out=buf114)
            del arg56_1
            buf115 = reinterpret_tensor(buf113, (2, 128, 768), (98304, 768, 1), 0); del buf113  # reuse
            # Topologically Sorted Source Nodes: [linear_39, silu_5, linear_40, mul_73], Original ATen: [aten._unsafe_view, aten.silu, aten.mul]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_mul_silu_3.run(buf115, buf114, 196608, stream=raw_stream0)
            del buf114
            assert_size_stride(arg57_1, (288, 768), (768, 1), 'input')
            buf116 = reinterpret_tensor(buf112, (256, 288), (288, 1), 0); del buf112  # reuse
            # Topologically Sorted Source Nodes: [linear_39, silu_5, linear_40, mul_73, linear_41], Original ATen: [aten._unsafe_view, aten.silu, aten.mul, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf115, (256, 768), (768, 1), 0), reinterpret_tensor(arg57_1, (768, 288), (1, 768), 0), out=buf116)
            del arg57_1
            del buf115
            buf117 = empty_strided_cuda((2, 128, 1), (128, 1, 256), torch.float32)
            # Topologically Sorted Source Nodes: [linear_41, out_5, pow_13, mean_12], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_mean_pow_11.run(buf110, buf116, buf117, 256, 288, stream=raw_stream0)
            assert_size_stride(arg58_1, (288, ), (1, ), 'input')
            buf118 = empty_strided_cuda((2, 1, 288), (288, 288, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_41, out_5, pow_13, mean_12, add_36, rsqrt_12, mul_74, h_8, getitem_26], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.lift_fresh, aten.index]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_add_index_lift_fresh_mean_mul_pow_rsqrt_12.run(buf110, buf116, buf117, arg58_1, buf118, 576, stream=raw_stream0)
            del arg58_1
            del buf110
            del buf116
            del buf117
            buf119 = empty_strided_cuda((2, 32000), (32000, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_41, out_5, pow_13, mean_12, add_36, rsqrt_12, mul_74, h_8, getitem_26, logits], Original ATen: [aten._unsafe_view, aten.add, aten.pow, aten.mean, aten.rsqrt, aten.mul, aten.lift_fresh, aten.index, aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf118, (2, 288), (288, 1), 0), reinterpret_tensor(arg1_1, (288, 32000), (1, 288), 0), out=buf119)
            del arg1_1
            del buf118
        return (reinterpret_tensor(buf119, (2, 1, 32000), (32000, 32000, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 128), (128, 1), device='cuda:0', dtype=torch.int64)
    arg1_1 = rand_strided((32000, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((256, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((256, 24), (24, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg6_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg7_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg8_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg9_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg10_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg11_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg12_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg13_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg14_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg15_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg16_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg17_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg18_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg19_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg20_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg21_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg22_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg23_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg24_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg25_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg26_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg27_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg28_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg29_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg30_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg31_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg32_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg33_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg34_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg35_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg36_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg37_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg38_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg39_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg40_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg41_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg42_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg43_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg44_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg45_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg46_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg47_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg48_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg49_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg50_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg51_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg52_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg53_1 = rand_strided((288, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg54_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg55_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg56_1 = rand_strided((768, 288), (288, 1), device='cuda:0', dtype=torch.float32)
    arg57_1 = rand_strided((288, 768), (768, 1), device='cuda:0', dtype=torch.float32)
    arg58_1 = rand_strided((288, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1, arg6_1, arg7_1, arg8_1, arg9_1, arg10_1, arg11_1, arg12_1, arg13_1, arg14_1, arg15_1, arg16_1, arg17_1, arg18_1, arg19_1, arg20_1, arg21_1, arg22_1, arg23_1, arg24_1, arg25_1, arg26_1, arg27_1, arg28_1, arg29_1, arg30_1, arg31_1, arg32_1, arg33_1, arg34_1, arg35_1, arg36_1, arg37_1, arg38_1, arg39_1, arg40_1, arg41_1, arg42_1, arg43_1, arg44_1, arg45_1, arg46_1, arg47_1, arg48_1, arg49_1, arg50_1, arg51_1, arg52_1, arg53_1, arg54_1, arg55_1, arg56_1, arg57_1, arg58_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

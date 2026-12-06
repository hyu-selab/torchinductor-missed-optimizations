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


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/7w/c7w6hainjjkpreec4wahemlf4shgahnia5hkmmpmwuxgh32djsbp.py
# Topologically Sorted Source Nodes: [linear, view, q, chunk, getitem_1, arange, pos, getitem_2, float_2, matmul, freqs, emb, mul, c, chunk_1, mul_1, s, chunk_2, mul_2, mul_3, sub, mul_4, mul_5, add, q_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.unsqueeze, aten.arange, aten._to_copy, aten.bmm, aten.cat, aten.mul, aten.sub, aten.add]
# Source node to ATen node mapping:
#   add => add
#   arange => iota
#   c => unsqueeze_5
#   chunk => split
#   chunk_1 => split_1
#   chunk_2 => split_2
#   emb => clone, expand_2, unsqueeze_4, view_3
#   float_2 => convert_element_type
#   freqs => permute
#   getitem_1 => unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3
#   linear => view_5
#   matmul => mul
#   mul => cos
#   mul_1 => sin
#   mul_2 => mul_3
#   mul_3 => mul_4
#   mul_4 => mul_5
#   mul_5 => mul_6
#   pos => unsqueeze
#   q => permute_2
#   q_1 => cat
#   s => unsqueeze_6
#   sub => sub
#   view => view_6
# Graph fragment:
#   %mm : Tensor "f32[256, 512][512, 1]cuda:0" = PlaceHolder[target=mm]
#   %arg1_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %view_5 : Tensor "f32[2, 128, 512][65536, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm, [2, 128, 512]), kwargs = {})
#   %view_6 : Tensor "f32[2, 128, 8, 64][65536, 512, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_5, [2, 128, 8, 64]), kwargs = {})
#   %permute_2 : Tensor "f32[2, 8, 128, 64][65536, 64, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_6, [0, 2, 1, 3]), kwargs = {})
#   %split : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_2, 32, -1), kwargs = {})
#   %unsqueeze_1 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 0), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %iota : Tensor "i64[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (128,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_3, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand, %expand_1), kwargs = {})
#   %permute : Tensor "f32[1, 128, 32][4096, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 128, 1, 32][4096, 1, 4096, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute, 2), kwargs = {})
#   %expand_2 : Tensor "f32[1, 128, 2, 32][4096, 1, 0, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_4, [1, 128, 2, 32]), kwargs = {})
#   %clone : Tensor "f32[1, 128, 2, 32][8192, 64, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 128, 64]), kwargs = {})
#   %cos : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view_3,), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %split_1 : [num_users=1] = call_function[target=torch.ops.aten.split.Tensor](args = (%unsqueeze_5, 32, -1), kwargs = {})
#   %sin : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view_3,), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %split_2 : [num_users=1] = call_function[target=torch.ops.aten.split.Tensor](args = (%unsqueeze_6, 32, -1), kwargs = {})
#   %mul_3 : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem, %getitem_2), kwargs = {})
#   %mul_4 : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_1, %getitem_4), kwargs = {})
#   %sub : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_3, %mul_4), kwargs = {})
#   %mul_5 : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_1, %getitem_2), kwargs = {})
#   %mul_6 : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem, %getitem_4), kwargs = {})
#   %add : Tensor "f32[2, 8, 128, 32][32768, 32, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_6), kwargs = {})
#   %cat : Tensor "f32[2, 8, 128, 64][65536, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%sub, %add], -1), kwargs = {})
#   return %expand_5
triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_0 = async_compile.triton('triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_0', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_0', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 2621568}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x4 = xindex // 64
    x2 = ((xindex // 512) % 128)
    x1 = ((xindex // 64) % 8)
    x3 = xindex // 65536
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 32, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (64*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (((x0) % 32)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp9 = (x2).to(tl.float32)
    tmp10 = (tmp9).to(tl.float32)
    tmp11 = tmp8 * tmp10
    tmp12 = tl_math.cos(tmp11)
    tmp13 = tmp7 * tmp12
    tmp14 = tl.load(in_ptr0 + (32 + 64*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp15 = tl_math.sin(tmp11)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp13 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp6, tmp17, tmp18)
    tmp20 = tmp0 >= tmp5
    tmp21 = tl.full([1], 64, tl.int64)
    tmp22 = tmp0 < tmp21
    tmp23 = tl.load(in_ptr0 + (32 + 64*x4 + ((-32) + x0)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr1 + ((((-32) + x0) % 32)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp25 = (x2).to(tl.float32)
    tmp26 = (tmp25).to(tl.float32)
    tmp27 = tmp24 * tmp26
    tmp28 = tl_math.cos(tmp27)
    tmp29 = tmp23 * tmp28
    tmp30 = tl.load(in_ptr0 + (64*x4 + ((-32) + x0)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp31 = tl_math.sin(tmp27)
    tmp32 = tmp30 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp20, tmp33, tmp34)
    tmp36 = tl.where(tmp6, tmp19, tmp35)
    tl.store(out_ptr0 + (x0 + 64*x2 + 8192*x1 + 65536*x3), tmp36, None)
''', device_str='cuda')


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/uz/cuzzj34dfzgroqphscj2d4zmgdmvp4tfjb3u4dx5ug2oz3tueoz2.py
# Topologically Sorted Source Nodes: [getitem_1, arange, pos, getitem_2, float_2, matmul, freqs, emb, mul, c, mul_1, s, linear_1, view_1, k, chunk_3, chunk_4, chunk_5, mul_6, mul_7, sub_1, mul_8, mul_9, add_1, k_1], Original ATen: [aten.unsqueeze, aten.arange, aten._to_copy, aten.bmm, aten.transpose, aten.cat, aten.mul, aten._unsafe_view, aten.view, aten.split, aten.sub, aten.add]
# Source node to ATen node mapping:
#   add_1 => add_1
#   arange => iota
#   c => unsqueeze_5
#   chunk_3 => split_3
#   chunk_4 => split_4
#   chunk_5 => split_5
#   emb => clone, expand_2, unsqueeze_4, view_3
#   float_2 => convert_element_type
#   freqs => permute
#   getitem_1 => unsqueeze_1, unsqueeze_2
#   getitem_2 => unsqueeze_3
#   k => permute_4
#   k_1 => cat_1
#   linear_1 => view_8
#   matmul => mul
#   mul => cos
#   mul_1 => sin
#   mul_6 => mul_7
#   mul_7 => mul_8
#   mul_8 => mul_9
#   mul_9 => mul_10
#   pos => unsqueeze
#   s => unsqueeze_6
#   sub_1 => sub_1
#   view_1 => view_9
# Graph fragment:
#   %mm_1 : Tensor "f32[256, 256][256, 1]cuda:0" = PlaceHolder[target=mm_1]
#   %arg1_1 : Tensor "f32[32][1]cuda:0" = PlaceHolder[target=arg1_1]
#   %unsqueeze_1 : Tensor "f32[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%arg1_1, 0), kwargs = {})
#   %unsqueeze_2 : Tensor "f32[1, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 2), kwargs = {})
#   %iota : Tensor "i64[128][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (128,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[1, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 0), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 1), kwargs = {})
#   %convert_element_type : Tensor "f32[1, 1, 128][128, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.convert_element_type.default](args = (%unsqueeze_3, torch.float32), kwargs = {})
#   %mul : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%expand, %expand_1), kwargs = {})
#   %permute : Tensor "f32[1, 128, 32][4096, 1, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%mul, [0, 2, 1]), kwargs = {})
#   %unsqueeze_4 : Tensor "f32[1, 128, 1, 32][4096, 1, 4096, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute, 2), kwargs = {})
#   %expand_2 : Tensor "f32[1, 128, 2, 32][4096, 1, 0, 128]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_4, [1, 128, 2, 32]), kwargs = {})
#   %clone : Tensor "f32[1, 128, 2, 32][8192, 64, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_2,), kwargs = {memory_format: torch.contiguous_format})
#   %view_3 : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%clone, [1, 128, 64]), kwargs = {})
#   %cos : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cos.default](args = (%view_3,), kwargs = {})
#   %unsqueeze_5 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cos, 1), kwargs = {})
#   %sin : Tensor "f32[1, 128, 64][8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sin.default](args = (%view_3,), kwargs = {})
#   %unsqueeze_6 : Tensor "f32[1, 1, 128, 64][8192, 8192, 64, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%sin, 1), kwargs = {})
#   %view_8 : Tensor "f32[2, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_1, [2, 128, 256]), kwargs = {})
#   %view_9 : Tensor "f32[2, 128, 4, 64][32768, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_8, [2, 128, 4, 64]), kwargs = {})
#   %permute_4 : Tensor "f32[2, 4, 128, 64][32768, 64, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_9, [0, 2, 1, 3]), kwargs = {})
#   %split_3 : [num_users=2] = call_function[target=torch.ops.aten.split.Tensor](args = (%permute_4, 32, -1), kwargs = {})
#   %split_4 : [num_users=1] = call_function[target=torch.ops.aten.split.Tensor](args = (%unsqueeze_5, 32, -1), kwargs = {})
#   %split_5 : [num_users=1] = call_function[target=torch.ops.aten.split.Tensor](args = (%unsqueeze_6, 32, -1), kwargs = {})
#   %mul_7 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_6, %getitem_8), kwargs = {})
#   %mul_8 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_7, %getitem_10), kwargs = {})
#   %sub_1 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_7, %mul_8), kwargs = {})
#   %mul_9 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_7, %getitem_8), kwargs = {})
#   %mul_10 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%getitem_6, %getitem_10), kwargs = {})
#   %add_1 : Tensor "f32[2, 4, 128, 32][16384, 32, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_9, %mul_10), kwargs = {})
#   %cat_1 : Tensor "f32[2, 4, 128, 64][32768, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.cat.default](args = ([%sub_1, %add_1], -1), kwargs = {})
#   return %cat_1
triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_1 = async_compile.triton('triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_1', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_1', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 6, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1310848}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_1(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 65536
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x4 = xindex // 64
    x2 = ((xindex // 256) % 128)
    x1 = ((xindex // 64) % 4)
    x3 = xindex // 32768
    tmp0 = (x0).to(tl.int32)
    tmp1 = tl.full([1], 0, tl.int64)
    tmp2 = tmp0 >= tmp1
    tmp3 = (x0).to(tl.int64)
    tmp4 = (tmp3).to(tl.int64)
    tmp5 = tl.full([1], 32, tl.int64)
    tmp6 = tmp4 < tmp5
    tmp7 = tl.load(in_ptr0 + (64*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp8 = tl.load(in_ptr1 + (((x0) % 32)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp9 = (x2).to(tl.float32)
    tmp10 = (tmp9).to(tl.float32)
    tmp11 = tmp8 * tmp10
    tmp12 = tl_math.cos(tmp11)
    tmp13 = tmp7 * tmp12
    tmp14 = tl.load(in_ptr0 + (32 + 64*x4 + (x0)), tmp6, eviction_policy='evict_last', other=0.0)
    tmp15 = tl_math.sin(tmp11)
    tmp16 = tmp14 * tmp15
    tmp17 = tmp13 - tmp16
    tmp18 = tl.full(tmp17.shape, 0.0, tmp17.dtype)
    tmp19 = tl.where(tmp6, tmp17, tmp18)
    tmp20 = tmp0 >= tmp5
    tmp21 = tl.full([1], 64, tl.int64)
    tmp22 = tmp0 < tmp21
    tmp23 = tl.load(in_ptr0 + (32 + 64*x4 + ((-32) + x0)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp24 = tl.load(in_ptr1 + ((((-32) + x0) % 32)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp25 = (x2).to(tl.float32)
    tmp26 = (tmp25).to(tl.float32)
    tmp27 = tmp24 * tmp26
    tmp28 = tl_math.cos(tmp27)
    tmp29 = tmp23 * tmp28
    tmp30 = tl.load(in_ptr0 + (64*x4 + ((-32) + x0)), tmp20, eviction_policy='evict_last', other=0.0)
    tmp31 = tl_math.sin(tmp27)
    tmp32 = tmp30 * tmp31
    tmp33 = tmp29 + tmp32
    tmp34 = tl.full(tmp33.shape, 0.0, tmp33.dtype)
    tmp35 = tl.where(tmp20, tmp33, tmp34)
    tmp36 = tl.where(tmp6, tmp19, tmp35)
    tl.store(out_ptr0 + (x0 + 64*x2 + 8192*x1 + 32768*x3), tmp36, None)
''', device_str='cuda')


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/al/caljm7ct4mgg57nng4fko4qahbk3zgyw3cgmjwgvtdrs25t2xazf.py
# Topologically Sorted Source Nodes: [getitem_15, expand, k_2], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   expand => expand_3
#   getitem_15 => unsqueeze_7
#   k_2 => clone_2
# Graph fragment:
#   %cat_1 : Tensor "f32[2, 4, 128, 64][32768, 8192, 64, 1]cuda:0" = PlaceHolder[target=cat_1]
#   %unsqueeze_7 : Tensor "f32[2, 4, 1, 128, 64][32768, 8192, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%cat_1, 2), kwargs = {})
#   %expand_3 : Tensor "f32[2, 4, 2, 128, 64][32768, 8192, 0, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_7, [2, 4, 2, 128, 64]), kwargs = {})
#   %clone_2 : Tensor "f32[2, 4, 2, 128, 64][65536, 16384, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_3,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_2
triton_poi_fused_clone_expand_unsqueeze_2 = async_compile.triton('triton_poi_fused_clone_expand_unsqueeze_2', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_expand_unsqueeze_2', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1310720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_expand_unsqueeze_2(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 8192)
    x2 = xindex // 16384
    x3 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 8192*x2), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x3), tmp0, None)
''', device_str='cuda')


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/wg/cwggsgy5s6wldks7iyu2hduhpmmsrgrcwlyo3mtcozdblqvuwwxc.py
# Topologically Sorted Source Nodes: [matmul_1, a_2], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.amax, aten.sub, aten._softmax]
# Source node to ATen node mapping:
#   a_2 => div, exp, sum_1, where_self
#   matmul_1 => view_17
# Graph fragment:
#   %bmm : Tensor "f32[16, 128, 128][16384, 128, 1]cuda:0" = PlaceHolder[target=bmm]
#   %any_dims : Tensor "b8[2, 8, 128, 1][1024, 128, 1, 2048]cuda:0" = PlaceHolder[target=any_dims]
#   %amax_default : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 2048]cuda:0" = PlaceHolder[target=amax_default]
#   %amax_default_1 : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 2048]cuda:0" = PlaceHolder[target=amax_default_1]
#   %sum_1 : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 2048]cuda:0" = PlaceHolder[target=sum_1]
#   %view_17 : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm, [2, 8, 128, 128]), kwargs = {})
#   %mul_tensor : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=4] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, 0.125), kwargs = {})
#   %eq_tensor : Tensor "b8[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.eq.Tensor](args = (%mul_tensor, %mul_tensor), kwargs = {})
#   %abs_default : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.abs.default](args = (%mul_tensor,), kwargs = {})
#   %ne_scalar : Tensor "b8[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ne.Scalar](args = (%abs_default, inf), kwargs = {})
#   %mul_tensor_3 : Tensor "b8[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%eq_tensor, %ne_scalar), kwargs = {})
#   %logical_not_default : Tensor "b8[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%mul_tensor_3,), kwargs = {})
#   %any_dims : Tensor "b8[2, 8, 128, 1][1024, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.any.dims](args = (%logical_not_default, [-1], True), kwargs = {})
#   %logical_not_default_1 : Tensor "b8[2, 8, 128, 1][1024, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.logical_not.default](args = (%any_dims,), kwargs = {})
#   %mul_tensor_1 : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_17, 1), kwargs = {})
#   %amax_default : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor_1, [-1], True), kwargs = {})
#   %sub_tensor : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor_1, %amax_default), kwargs = {})
#   %mul_tensor_2 : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_tensor, 0.125), kwargs = {})
#   %amax_default_1 : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.amax.default](args = (%mul_tensor, [-1], True), kwargs = {})
#   %sub_tensor_1 : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%mul_tensor, %amax_default_1), kwargs = {})
#   %where_self : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%logical_not_default_1, %mul_tensor_2, %sub_tensor_1), kwargs = {})
#   %exp : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.exp.default](args = (%where_self,), kwargs = {})
#   %sum_1 : Tensor "f32[2, 8, 128, 1][1024, 128, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sum.dim_IntList](args = (%exp, [-1], True), kwargs = {})
#   %div : Tensor "f32[2, 8, 128, 128][131072, 16384, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%exp, %sum_1), kwargs = {})
#   return %any_dims,%amax_default,%amax_default_1,%sum_1,%expand_7
triton_per_fused__softmax_abs_all_amax_eq_mul_ne_sub_view_3 = async_compile.triton('triton_per_fused__softmax_abs_all_amax_eq_mul_ne_sub_view_3', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.persistent_reduction(
    size_hints={'x': 2048, 'r0_': 128},
    reduction_hint=ReductionHint.INNER,
    filename=__file__,
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__softmax_abs_all_amax_eq_mul_ne_sub_view_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': True, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 0, 'r0_': 3145728}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__softmax_abs_all_amax_eq_mul_ne_sub_view_3(in_out_ptr0, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 2048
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
    tmp1 = tl.full([1, 1], 0.125, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tmp2 == tmp2
    tmp4 = tl_math.abs(tmp2)
    tmp5 = tl.full([1, 1], float("inf"), tl.float32)
    tmp6 = tmp4 != tmp5
    tmp7 = tmp3 & tmp6
    tmp8 = tmp7 == 0
    tmp9 = tl.broadcast_to(tmp8, [XBLOCK, R0_BLOCK])
    tmp11 = tl.where(xmask, tmp9, False)
    tmp12 = triton_helpers.any(tmp11, 1)[:, None].to(tl.int1)
    tmp13 = tl.full([1, 1], 1.0, tl.float32)
    tmp14 = tmp0 * tmp13
    tmp15 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp17 = tl.where(xmask, tmp15, float("-inf"))
    tmp18 = triton_helpers.max2(tmp17, 1)[:, None].to(tl.float32)
    tmp19 = tl.broadcast_to(tmp2, [XBLOCK, R0_BLOCK])
    tmp21 = tl.where(xmask, tmp19, float("-inf"))
    tmp22 = triton_helpers.max2(tmp21, 1)[:, None].to(tl.float32)
    tmp23 = tmp12 == 0
    tmp24 = tmp14 - tmp18
    tmp25 = tmp24 * tmp1
    tmp26 = tmp2 - tmp22
    tmp27 = tl.where(tmp23, tmp25, tmp26)
    tmp28 = libdevice.exp(tmp27)
    tmp29 = tl.broadcast_to(tmp28, [XBLOCK, R0_BLOCK])
    tmp31 = tl.where(xmask, tmp29, 0)
    tmp32 = tl.sum(tmp31, 1)[:, None].to(tl.float32)
    tmp33 = (tmp28 / tmp32)
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp33, xmask)
''', device_str='cuda')


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/f4/cf4mytwxntzpoowyjl4a2xrsqeogcad4wr5dd23zpyewa2q45gxd.py
# Topologically Sorted Source Nodes: [linear_2, view_2, v, getitem_16, expand_1, v_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.unsqueeze, aten.expand, aten.clone]
# Source node to ATen node mapping:
#   expand_1 => expand_4
#   getitem_16 => unsqueeze_8
#   linear_2 => view_11
#   v => permute_6
#   v_1 => clone_3
#   view_2 => view_12
# Graph fragment:
#   %mm_2 : Tensor "f32[256, 256][256, 1]cuda:0" = PlaceHolder[target=mm_2]
#   %view_11 : Tensor "f32[2, 128, 256][32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%mm_2, [2, 128, 256]), kwargs = {})
#   %view_12 : Tensor "f32[2, 128, 4, 64][32768, 256, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%view_11, [2, 128, 4, 64]), kwargs = {})
#   %permute_6 : Tensor "f32[2, 4, 128, 64][32768, 64, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_12, [0, 2, 1, 3]), kwargs = {})
#   %unsqueeze_8 : Tensor "f32[2, 4, 1, 128, 64][32768, 64, 32768, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%permute_6, 2), kwargs = {})
#   %expand_4 : Tensor "f32[2, 4, 2, 128, 64][32768, 64, 0, 256, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%unsqueeze_8, [2, 4, 2, 128, 64]), kwargs = {})
#   %clone_3 : Tensor "f32[2, 4, 2, 128, 64][65536, 16384, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%expand_4,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_3
triton_poi_fused__unsafe_view_clone_expand_transpose_unsqueeze_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_clone_expand_transpose_unsqueeze_view_4', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_clone_expand_transpose_unsqueeze_view_4', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1310720}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_clone_expand_transpose_unsqueeze_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 128)
    x3 = ((xindex // 16384) % 4)
    x4 = xindex // 65536
    x5 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x3 + 256*x1 + 32768*x4), None, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x5), tmp0, None)
''', device_str='cuda')


# kernel path: /artifact/work/cases2/cache/inductor/tmptin90t62/tl/ctl5h3adtu6drjefdmeqn5e7hrjuto2z56cnt3a4geezl5phbbmr.py
# Topologically Sorted Source Nodes: [matmul_2, transpose_5, reshape_2], Original ATen: [aten.view, aten.transpose, aten.clone]
# Source node to ATen node mapping:
#   matmul_2 => view_20
#   reshape_2 => clone_4
#   transpose_5 => permute_8
# Graph fragment:
#   %bmm_1 : Tensor "f32[16, 128, 64][8192, 64, 1]cuda:0" = PlaceHolder[target=bmm_1]
#   %view_20 : Tensor "f32[2, 8, 128, 64][65536, 8192, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%bmm_1, [2, 8, 128, 64]), kwargs = {})
#   %permute_8 : Tensor "f32[2, 128, 8, 64][65536, 64, 8192, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.permute.default](args = (%view_20, [0, 2, 1, 3]), kwargs = {})
#   %clone_4 : Tensor "f32[2, 128, 8, 64][65536, 512, 64, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.clone.default](args = (%permute_8,), kwargs = {memory_format: torch.contiguous_format})
#   return %clone_4
triton_poi_fused_clone_transpose_view_5 = async_compile.triton('triton_poi_fused_clone_transpose_view_5', '''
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
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_clone_transpose_view_5', 'mutated_arg_names': [], 'optimize_mem': True, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 1572864}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': True, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_clone_transpose_view_5(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 131072
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = (xindex % 64)
    x1 = ((xindex // 64) % 8)
    x2 = ((xindex // 512) % 128)
    x3 = xindex // 65536
    x4 = xindex
    tmp0 = tl.load(in_ptr0 + (x0 + 64*x2 + 8192*x1 + 65536*x3), None)
    tl.store(out_ptr0 + (x4), tmp0, None)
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
        arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1 = args
        args.clear()
        assert_size_stride_grouped((arg0_1, arg2_1), ((2, 128, 512), (512, 512)), ((65536, 512, 1), (512, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            arg0_1 = copy_if_misaligned(arg0_1)
            buf0 = empty_strided_cuda((256, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(arg0_1, (256, 512), (512, 1), 0), reinterpret_tensor(arg2_1, (512, 512), (1, 512), 0), out=buf0)
            del arg2_1
            assert_size_stride(arg3_1, (256, 512), (512, 1), 'input')
            buf1 = empty_strided_cuda((256, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_1], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(arg0_1, (256, 512), (512, 1), 0), reinterpret_tensor(arg3_1, (512, 256), (1, 512), 0), out=buf1)
            del arg3_1
            assert_size_stride(arg1_1, (32, ), (1, ), 'input')
            buf2 = empty_strided_cuda((2, 8, 128, 64), (65536, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear, view, q, chunk, getitem_1, arange, pos, getitem_2, float_2, matmul, freqs, emb, mul, c, chunk_1, mul_1, s, chunk_2, mul_2, mul_3, sub, mul_4, mul_5, add, q_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.split, aten.unsqueeze, aten.arange, aten._to_copy, aten.bmm, aten.cat, aten.mul, aten.sub, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_0.run(buf0, arg1_1, buf2, 131072, stream=raw_stream0)
            buf3 = empty_strided_cuda((2, 4, 128, 64), (32768, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [getitem_1, arange, pos, getitem_2, float_2, matmul, freqs, emb, mul, c, mul_1, s, linear_1, view_1, k, chunk_3, chunk_4, chunk_5, mul_6, mul_7, sub_1, mul_8, mul_9, add_1, k_1], Original ATen: [aten.unsqueeze, aten.arange, aten._to_copy, aten.bmm, aten.transpose, aten.cat, aten.mul, aten._unsafe_view, aten.view, aten.split, aten.sub, aten.add]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy__unsafe_view_add_arange_bmm_cat_mul_split_sub_transpose_unsqueeze_view_1.run(buf1, arg1_1, buf3, 65536, stream=raw_stream0)
            del arg1_1
            del buf1
            buf4 = reinterpret_tensor(buf0, (2, 4, 2, 128, 64), (65536, 16384, 8192, 64, 1), 0); del buf0  # reuse
            # Topologically Sorted Source Nodes: [getitem_15, expand, k_2], Original ATen: [aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_expand_unsqueeze_2.run(buf3, buf4, 131072, stream=raw_stream0)
            del buf3
            buf5 = empty_strided_cuda((16, 128, 128), (16384, 128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_1, getitem_15, expand, k_2, transpose_4], Original ATen: [aten.view, aten.unsqueeze, aten.expand, aten.clone, aten._unsafe_view, aten.transpose, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf2, (16, 128, 64), (8192, 64, 1), 0), reinterpret_tensor(buf4, (16, 64, 128), (8192, 1, 64), 0), out=buf5)
            del buf2
            del buf4
            buf11 = reinterpret_tensor(buf5, (2, 8, 128, 128), (131072, 16384, 128, 1), 0); del buf5  # reuse
            # Topologically Sorted Source Nodes: [matmul_1, a_2], Original ATen: [aten.view, aten.mul, aten.eq, aten.abs, aten.ne, aten.all, aten.amax, aten.sub, aten._softmax]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__softmax_abs_all_amax_eq_mul_ne_sub_view_3.run(buf11, 2048, 128, stream=raw_stream0)
            assert_size_stride(arg4_1, (256, 512), (512, 1), 'input')
            buf10 = empty_strided_cuda((256, 256), (256, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_2], Original ATen: [aten.view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(arg0_1, (256, 512), (512, 1), 0), reinterpret_tensor(arg4_1, (512, 256), (1, 512), 0), out=buf10)
            del arg0_1
            del arg4_1
            buf12 = empty_strided_cuda((2, 4, 2, 128, 64), (65536, 16384, 8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [linear_2, view_2, v, getitem_16, expand_1, v_1], Original ATen: [aten._unsafe_view, aten.view, aten.transpose, aten.unsqueeze, aten.expand, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_clone_expand_transpose_unsqueeze_view_4.run(buf10, buf12, 131072, stream=raw_stream0)
            del buf10
            buf13 = empty_strided_cuda((16, 128, 64), (8192, 64, 1), torch.float32)
            # Topologically Sorted Source Nodes: [matmul_1, a_2, matmul_2, linear_2, view_2, v, getitem_16, expand_1, v_1], Original ATen: [aten.view, aten.mul, aten.all, aten.sub, aten._softmax, aten._unsafe_view, aten.transpose, aten.unsqueeze, aten.expand, aten.clone, aten.bmm]
            extern_kernels.bmm(reinterpret_tensor(buf11, (16, 128, 128), (16384, 128, 1), 0), reinterpret_tensor(buf12, (16, 128, 64), (8192, 64, 1), 0), out=buf13)
            del buf11
            buf14 = reinterpret_tensor(buf12, (2, 128, 8, 64), (65536, 512, 64, 1), 0); del buf12  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, transpose_5, reshape_2], Original ATen: [aten.view, aten.transpose, aten.clone]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_clone_transpose_view_5.run(buf13, buf14, 131072, stream=raw_stream0)
            assert_size_stride(arg5_1, (512, 512), (512, 1), 'input')
            buf15 = reinterpret_tensor(buf13, (256, 512), (512, 1), 0); del buf13  # reuse
            # Topologically Sorted Source Nodes: [matmul_2, transpose_5, reshape_2, linear_3], Original ATen: [aten.view, aten.transpose, aten.clone, aten._unsafe_view, aten.t, aten.mm]
            extern_kernels.mm(reinterpret_tensor(buf14, (256, 512), (512, 1), 0), reinterpret_tensor(arg5_1, (512, 512), (1, 512), 0), out=buf15)
            del arg5_1
            del buf14
        return (reinterpret_tensor(buf15, (2, 128, 512), (65536, 512, 1), 0), )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    arg0_1 = rand_strided((2, 128, 512), (65536, 512, 1), device='cuda:0', dtype=torch.float32)
    arg1_1 = rand_strided((32, ), (1, ), device='cuda:0', dtype=torch.float32)
    arg2_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg3_1 = rand_strided((256, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg4_1 = rand_strided((256, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    arg5_1 = rand_strided((512, 512), (512, 1), device='cuda:0', dtype=torch.float32)
    return [arg0_1, arg1_1, arg2_1, arg3_1, arg4_1, arg5_1]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))

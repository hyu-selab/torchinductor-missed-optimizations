# AOT ID: ['0_forward']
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


# kernel path: /workspace/work/survey/cache/nz/cnzwweg4fpoit3rchlk4djeybch2oikqhv4owgxcw6zjpmavdid3.py
# Topologically Sorted Source Nodes: [position_ids, buffered_token_type_ids, buffered_token_type_ids_1], Original ATen: [aten.slice, aten.expand, aten.gather]
# Source node to ATen node mapping:
#   buffered_token_type_ids => expand
#   buffered_token_type_ids_1 => gather
#   position_ids => slice_1
# Graph fragment:
#   %primals_2 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_3 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=primals_3]
#   %slice_1 : Tensor "i64[1, 32][512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_2, 1, 0, 32), kwargs = {})
#   %expand : Tensor "i64[1, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%primals_3, [1, -1]), kwargs = {})
#   %gather : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%expand, 1, %slice_1), kwargs = {})
#   return %gather
triton_poi_fused_expand_gather_slice_0 = async_compile.triton('triton_poi_fused_expand_gather_slice_0', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*i64', 'out_ptr0': '*i64', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused_expand_gather_slice_0', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 768}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused_expand_gather_slice_0(in_ptr0, in_ptr1, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), xmask)
    tl.device_assert(((0 <= tmp0) & (tmp0 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 512")
    tmp2 = tl.load(in_ptr1 + (tmp0), xmask, eviction_policy='evict_last')
    tl.store(out_ptr0 + (x0), tmp2, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7p/c7pjt6qmbmkkpg7glz353ritqbv7ikmvvipid2g7a4nkdm5vcf6d.py
# Topologically Sorted Source Nodes: [position_ids, buffered_token_type_ids, buffered_token_type_ids_1, token_type_ids, inputs_embeds, token_type_embeddings, embeddings, position_embeddings, embeddings_1, embeddings_2, embeddings_3, div_4], Original ATen: [aten.slice, aten.expand, aten.gather, aten.embedding, aten.add, aten.native_layer_norm, aten.native_dropout, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   buffered_token_type_ids => expand
#   buffered_token_type_ids_1 => gather
#   div_4 => div_4
#   embeddings => add
#   embeddings_1 => add_1
#   embeddings_2 => add_2, add_3, mul, mul_1, rsqrt, sub, var_mean
#   embeddings_3 => gt, inductor_lookup_seed_default, inductor_random_default_4, mul_2, mul_3
#   inputs_embeds => embedding
#   position_embeddings => embedding_2
#   position_ids => slice_1
#   token_type_embeddings => embedding_1
#   token_type_ids => expand_1
# Graph fragment:
#   %primals_1 : Tensor "i64[2, 32][32, 1]cuda:0" = PlaceHolder[target=primals_1]
#   %primals_4 : Tensor "f32[30522, 128][128, 1]cuda:0" = PlaceHolder[target=primals_4]
#   %gather : Tensor "i64[1, 32][32, 1]cuda:0" = PlaceHolder[target=gather]
#   %primals_5 : Tensor "f32[2, 128][128, 1]cuda:0" = PlaceHolder[target=primals_5]
#   %primals_2 : Tensor "i64[1, 512][512, 1]cuda:0" = PlaceHolder[target=primals_2]
#   %primals_6 : Tensor "f32[512, 128][128, 1]cuda:0" = PlaceHolder[target=primals_6]
#   %add_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=add_1]
#   %inductor_seeds_default : Tensor "i64[5][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_random_default_4 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=inductor_random_default_4]
#   %getitem_1 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_1]
#   %buf3 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf3]
#   %gt : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt]
#   %mul : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul]
#   %primals_7 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_7]
#   %primals_8 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_8]
#   %slice_1 : Tensor "i64[1, 32][512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.slice.Tensor](args = (%primals_2, 1, 0, 32), kwargs = {})
#   %expand : Tensor "i64[1, 512][512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%primals_3, [1, -1]), kwargs = {})
#   %gather : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.gather.default](args = (%expand, 1, %slice_1), kwargs = {})
#   %expand_1 : Tensor "i64[2, 32][0, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.expand.default](args = (%gather, [2, 32]), kwargs = {})
#   %embedding : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_4, %primals_1, 0), kwargs = {})
#   %embedding_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_5, %expand_1), kwargs = {})
#   %add : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%embedding, %embedding_1), kwargs = {})
#   %embedding_2 : Tensor "f32[1, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.embedding.default](args = (%primals_6, %slice_1), kwargs = {})
#   %add_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%add, %embedding_2), kwargs = {})
#   %var_mean : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_1, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem, 1e-12), kwargs = {})
#   %rsqrt : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_2,), kwargs = {})
#   %sub : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_1, %getitem_1), kwargs = {})
#   %mul : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub, %rsqrt), kwargs = {})
#   %mul_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul, %primals_7), kwargs = {})
#   %add_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_1, %primals_8), kwargs = {})
#   %inductor_lookup_seed_default : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 0), kwargs = {})
#   %inductor_random_default_4 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([2, 32, 128], %inductor_lookup_seed_default, rand), kwargs = {})
#   %gt : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gt.Scalar](args = (%inductor_random_default_4, 0.1), kwargs = {})
#   %mul_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%gt, %add_3), kwargs = {})
#   %mul_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_2, 1.1111111111111112), kwargs = {})
#   %div_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt, 128), kwargs = {})
#   return %add_1,%getitem_1,%buf3,%inductor_random_default_4,%gt,%mul,%mul_3,%div_4
triton_per_fused_add_embedding_expand_gather_native_dropout_native_layer_norm_native_layer_norm_backward_slice_1 = async_compile.triton('triton_per_fused_add_embedding_expand_gather_native_dropout_native_layer_norm_native_layer_norm_backward_slice_1', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*i64', 'in_ptr3': '*fp32', 'in_ptr4': '*i64', 'in_ptr5': '*fp32', 'in_ptr6': '*i64', 'in_ptr7': '*fp32', 'in_ptr8': '*fp32', 'out_ptr3': '*i1', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]], (14,): [['tt.divisibility', 16]], (15,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused_add_embedding_expand_gather_native_dropout_native_layer_norm_native_layer_norm_backward_slice_1', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 1536, 'r0_': 148480}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused_add_embedding_expand_gather_native_dropout_native_layer_norm_native_layer_norm_backward_slice_1(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, in_ptr6, in_ptr7, in_ptr8, out_ptr3, out_ptr4, out_ptr5, load_seed_offset, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    x3 = xindex
    r0_2 = r0_index
    x0 = (xindex % 32)
    tmp0 = tl.load(in_ptr0 + (x3), xmask, eviction_policy='evict_last')
    tmp3 = tl.load(in_ptr2 + (x0), xmask, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr4 + (x0), xmask, eviction_policy='evict_last')
    tmp39 = tl.load(in_ptr7 + (r0_2), None, eviction_policy='evict_last')
    tmp41 = tl.load(in_ptr8 + (r0_2), None, eviction_policy='evict_last')
    tl.device_assert(((0 <= tmp0) & (tmp0 < 30522)) | ~(xmask), "index out of bounds: 0 <= tmp0 < 30522")
    tmp2 = tl.load(in_ptr1 + (r0_2 + 128*tmp0), xmask, eviction_policy='evict_first', other=0.0)
    tl.device_assert(((0 <= tmp3) & (tmp3 < 2)) | ~(xmask), "index out of bounds: 0 <= tmp3 < 2")
    tmp5 = tl.load(in_ptr3 + (r0_2 + 128*tmp3), xmask, eviction_policy='evict_first', other=0.0)
    tmp6 = tmp2 + tmp5
    tl.device_assert(((0 <= tmp7) & (tmp7 < 512)) | ~(xmask), "index out of bounds: 0 <= tmp7 < 512")
    tmp9 = tl.load(in_ptr5 + (r0_2 + 128*tmp7), xmask, eviction_policy='evict_first', other=0.0)
    tmp10 = tmp6 + tmp9
    tmp11 = tl.broadcast_to(tmp10, [XBLOCK, R0_BLOCK])
    tmp13 = tl.where(xmask, tmp11, 0)
    tmp14 = tl.broadcast_to(tmp11, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.sum(tmp16, 1)[:, None].to(tl.float32)
    tmp18 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp19 = (tmp17 / tmp18)
    tmp20 = tmp11 - tmp19
    tmp21 = tmp20 * tmp20
    tmp22 = tl.broadcast_to(tmp21, [XBLOCK, R0_BLOCK])
    tmp24 = tl.where(xmask, tmp22, 0)
    tmp25 = tl.sum(tmp24, 1)[:, None].to(tl.float32)
    tmp26 = tl.load(in_ptr6 + load_seed_offset)
    tmp27 = (r0_2 + 128*x3).to(tl.int32)
    tmp28 = tl.rand(tmp26, (tmp27).to(tl.uint32))
    tmp29 = tl.full([1, 1], 0.1, tl.float32)
    tmp30 = tmp28 > tmp29
    tmp31 = tmp10 - tmp19
    tmp32 = tl.full([1, 1], 128.0, tl.float32)
    tmp33 = (tmp25 / tmp32)
    tmp34 = tl.full([1, 1], 1e-12, tl.float32)
    tmp35 = tmp33 + tmp34
    tmp36 = libdevice.rsqrt(tmp35)
    tmp37 = tmp31 * tmp36
    tmp38 = tmp30.to(tl.float32)
    tmp40 = tmp37 * tmp39
    tmp42 = tmp40 + tmp41
    tmp43 = tmp38 * tmp42
    tmp44 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp45 = tmp43 * tmp44
    tmp46 = tl.full([1, 1], 0.0078125, tl.float32)
    tmp47 = tmp36 * tmp46
    tl.store(out_ptr3 + (r0_2 + 128*x3), tmp30, xmask)
    tl.store(in_out_ptr0 + (r0_2 + 128*x3), tmp37, xmask)
    tl.store(out_ptr4 + (r0_2 + 128*x3), tmp45, xmask)
    tl.store(out_ptr5 + (x3), tmp47, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/2j/c2j5cebva3jf4vtaztmg655ubjlexxwz2xraxmz6jnrwik73u6vk.py
# Topologically Sorted Source Nodes: [attention_mask, batch_arange, q_arange, batch_indices, q_indices, kv_indices, result, ge, result_1, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten._to_copy, aten.arange, aten.add, aten.unsqueeze, aten.new_ones, aten.ge, aten.bitwise_and, aten.index, aten.expand, aten.scalar_tensor, aten.where]
# Source node to ATen node mapping:
#   attention_mask => full_default
#   attention_mask_1 => expand_2
#   attn_output => full_default_2, full_default_3, where
#   batch_arange => iota
#   batch_indices => unsqueeze, unsqueeze_1, unsqueeze_2
#   ge => ge
#   getitem_5 => index
#   kv_indices => unsqueeze_8
#   q_arange => iota_2
#   q_indices => unsqueeze_3, unsqueeze_4, unsqueeze_5
#   result => full_default_1
#   result_1 => bitwise_and
#   result_2 => bitwise_and_1
# Graph fragment:
#   %full_default : Tensor "b8[2, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([2, 32], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %iota : Tensor "i64[2][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (2,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %iota_2 : Tensor "i64[32][1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.iota.default](args = (32,), kwargs = {start: 0, step: 1, dtype: torch.int64, device: cuda:0, requires_grad: False})
#   %unsqueeze : Tensor "i64[2, 1][1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota, 1), kwargs = {})
#   %unsqueeze_1 : Tensor "i64[2, 1, 1][1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze, 2), kwargs = {})
#   %unsqueeze_2 : Tensor "i64[2, 1, 1, 1][1, 1, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_1, 3), kwargs = {})
#   %unsqueeze_3 : Tensor "i64[1, 32][32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%iota_2, 0), kwargs = {})
#   %unsqueeze_4 : Tensor "i64[1, 1, 32][32, 32, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_3, 1), kwargs = {})
#   %unsqueeze_5 : Tensor "i64[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 3), kwargs = {})
#   %unsqueeze_8 : Tensor "i64[1, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.unsqueeze.default](args = (%unsqueeze_4, 2), kwargs = {})
#   %full_default_1 : Tensor "b8[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], True), kwargs = {dtype: torch.bool, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %ge : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.ge.Scalar](args = (%unsqueeze_5, 0), kwargs = {})
#   %bitwise_and : Tensor "b8[1, 1, 32, 1][32, 32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%full_default_1, %ge), kwargs = {})
#   %index : Tensor "b8[2, 1, 1, 32][32, 32, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.index.Tensor](args = (%full_default, [%unsqueeze_2, %unsqueeze_8]), kwargs = {})
#   %bitwise_and_1 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.bitwise_and.Tensor](args = (%bitwise_and, %index), kwargs = {})
#   %expand_2 : Tensor "b8[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.expand.default](args = (%bitwise_and_1, [2, -1, 32, 32]), kwargs = {})
#   %full_default_2 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], -inf), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %full_default_3 : Tensor "f32[][]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.full.default](args = ([], 0.0), kwargs = {dtype: torch.float32, layout: torch.strided, device: cuda:0, pin_memory: False})
#   %where : Tensor "f32[2, 1, 32, 32][1024, 1024, 32, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.where.self](args = (%expand_2, %full_default_3, %full_default_2), kwargs = {})
#   return %where
triton_poi_fused__to_copy_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_unsqueeze_where_2 = async_compile.triton('triton_poi_fused__to_copy_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_unsqueeze_where_2', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 2048}, 
    filename=__file__,
    triton_meta={'signature': {'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__to_copy_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_unsqueeze_where_2', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 0, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 16384}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__to_copy_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_unsqueeze_where_2(out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 2048
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = xindex < xnumel
    x1 = ((xindex // 32) % 32)
    x3 = xindex
    tmp0 = (x1).to(tl.int64)
    tmp1 = (tmp0).to(tl.int64)
    tmp2 = tl.full([1], 0, tl.int64)
    tmp3 = tmp1 >= tmp2
    tmp4 = tl.full([1], True, tl.int1)
    tmp5 = tmp4 & tmp3
    tmp6 = tmp5 & tmp4
    tmp7 = tl.full([1], 0.0, tl.float32)
    tmp8 = tl.full([1], float("-inf"), tl.float32)
    tmp9 = tl.where(tmp6, tmp7, tmp8)
    tl.store(out_ptr0 + (x3), tmp9, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/np/cnpix3nvhlswxbjanmhvp4kolmgkjxnubsilycrmeriqter2fi47.py
# Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_4, hidden_states_2, div_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_4 => add_6
#   div_3 => div_3
#   hidden_states => add_tensor_3, view_12
#   hidden_states_1 => gt_1, inductor_lookup_seed_default_1, inductor_random_default_3, mul_4, mul_5
#   hidden_states_2 => add_7, add_8, mul_6, mul_7, rsqrt_1, sub_1, var_mean_1
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[5][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_random_default_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=inductor_random_default_3]
#   %gt_1 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_1]
#   %primals_16 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_16]
#   %mm_default_3 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_3]
#   %mul_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_3]
#   %getitem_7 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_7]
#   %buf23 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf23]
#   %mul_6 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_6]
#   %primals_17 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_17]
#   %primals_18 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_18]
#   %add_tensor_3 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_16, %mm_default_3), kwargs = {})
#   %view_12 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_3, [2, 32, 128]), kwargs = {})
#   %inductor_lookup_seed_default_1 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 1), kwargs = {})
#   %inductor_random_default_3 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([2, 32, 128], %inductor_lookup_seed_default_1, rand), kwargs = {})
#   %gt_1 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gt.Scalar](args = (%inductor_random_default_3, 0.1), kwargs = {})
#   %mul_4 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%gt_1, %view_12), kwargs = {})
#   %mul_5 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_4, 1.1111111111111112), kwargs = {})
#   %add_6 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_5, %mul_3), kwargs = {})
#   %var_mean_1 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_6, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_7 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_6, 1e-12), kwargs = {})
#   %rsqrt_1 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_7,), kwargs = {})
#   %sub_1 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_6, %getitem_7), kwargs = {})
#   %mul_6 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_1, %rsqrt_1), kwargs = {})
#   %mul_7 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_6, %primals_17), kwargs = {})
#   %add_8 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_7, %primals_18), kwargs = {})
#   %div_3 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_1, 128), kwargs = {})
#   return %inductor_random_default_3,%gt_1,%getitem_7,%buf23,%mul_6,%add_8,%div_3
triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_3 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_3', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*i1', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'load_seed_offset': 'constexpr', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {'load_seed_offset': 1}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_3', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 214528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_3(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr4, out_ptr5, load_seed_offset, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp6 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp36 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = (r0_1 + 128*x0).to(tl.int32)
    tmp2 = tl.rand(tmp0, (tmp1).to(tl.uint32))
    tmp3 = tl.full([1, 1], 0.1, tl.float32)
    tmp4 = tmp2 > tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp22 = (tmp20 / tmp21)
    tmp23 = tmp14 - tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(xmask, tmp25, 0)
    tmp28 = tl.sum(tmp27, 1)[:, None].to(tl.float32)
    tmp29 = tmp13 - tmp22
    tmp30 = tl.full([1, 1], 128.0, tl.float32)
    tmp31 = (tmp28 / tmp30)
    tmp32 = tl.full([1, 1], 1e-12, tl.float32)
    tmp33 = tmp31 + tmp32
    tmp34 = libdevice.rsqrt(tmp33)
    tmp35 = tmp29 * tmp34
    tmp37 = tmp35 * tmp36
    tmp39 = tmp37 + tmp38
    tmp40 = tl.full([1, 1], 0.0078125, tl.float32)
    tmp41 = tmp34 * tmp40
    tl.store(out_ptr1 + (r0_1 + 128*x0), tmp4, xmask)
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp35, xmask)
    tl.store(out_ptr4 + (r0_1 + 128*x0), tmp39, xmask)
    tl.store(out_ptr5 + (x0), tmp41, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/7q/c7qzjvex3oenmjfbouk6sqp6x7pvglqgoir57wbsljhrg3miu2qd.py
# Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_5], Original ATen: [aten._unsafe_view, aten.gelu, aten.view]
# Source node to ATen node mapping:
#   hidden_states_3 => view_14
#   hidden_states_4 => add_9, erf, mul_10, mul_8, mul_9
#   hidden_states_5 => view_15
# Graph fragment:
#   %addmm_4 : Tensor "f32[64, 512][512, 1]cuda:0" = PlaceHolder[target=addmm_4]
#   %view_14 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%addmm_4, [2, 32, 512]), kwargs = {})
#   %mul_8 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.5), kwargs = {})
#   %mul_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%view_14, 0.7071067811865476), kwargs = {})
#   %erf : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.erf.default](args = (%mul_9,), kwargs = {})
#   %add_9 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%erf, 1), kwargs = {})
#   %mul_10 : Tensor "f32[2, 32, 512][16384, 512, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_8, %add_9), kwargs = {})
#   %view_15 : Tensor "f32[64, 512][512, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.reshape.default](args = (%mul_10, [64, 512]), kwargs = {})
#   return %view_15
triton_poi_fused__unsafe_view_gelu_view_4 = async_compile.triton('triton_poi_fused__unsafe_view_gelu_view_4', '''
import triton
import triton.language as tl

from torch._inductor.runtime import triton_helpers, triton_heuristics
from torch._inductor.runtime.triton_helpers import libdevice, math as tl_math
from torch._inductor.runtime.hints import AutotuneHint, ReductionHint, TileHint, DeviceProperties
triton_helpers.set_driver_to_gpu()

@triton_heuristics.pointwise(
    size_hints={'x': 32768}, 
    filename=__file__,
    triton_meta={'signature': {'in_ptr0': '*fp32', 'out_ptr0': '*fp32', 'xnumel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_poi_fused__unsafe_view_gelu_view_4', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': False, 'atomic_add_found': False, 'num_load': 1, 'num_store': 1, 'num_reduction': 0, 'autotune_hints': (), 'tiling_scores': {'x': 393216}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False},
    min_elem_per_thread=0
)
@triton.jit
def triton_poi_fused__unsafe_view_gelu_view_4(in_ptr0, out_ptr0, xnumel, XBLOCK : tl.constexpr):
    xnumel = 32768
    xoffset = tl.program_id(0) * XBLOCK
    xindex = xoffset + tl.arange(0, XBLOCK)[:]
    xmask = tl.full([XBLOCK], True, tl.int1)[:]
    x0 = xindex
    tmp0 = tl.load(in_ptr0 + (x0), None)
    tmp1 = tl.full([1], 0.5, tl.float32)
    tmp2 = tmp0 * tmp1
    tmp3 = tl.full([1], 0.7071067811865476, tl.float32)
    tmp4 = tmp0 * tmp3
    tmp5 = libdevice.erf(tmp4)
    tmp6 = tl.full([1], 1.0, tl.float32)
    tmp7 = tmp5 + tmp6
    tmp8 = tmp2 * tmp7
    tl.store(out_ptr0 + (x0), tmp8, None)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/t6/ct65znnmbbrxiqks4bxxmt4fhbe2gh55qknxbnxwegtod7w5z53l.py
# Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6, add_5, hidden_states_7, div_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_5 => add_10
#   div_2 => div_2
#   hidden_states_5 => add_tensor_2, view_16
#   hidden_states_6 => gt_2, inductor_lookup_seed_default_2, inductor_random_default_2, mul_11, mul_12
#   hidden_states_7 => add_11, add_12, mul_13, mul_14, rsqrt_2, sub_2, var_mean_2
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[5][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_random_default_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=inductor_random_default_2]
#   %gt_2 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_2]
#   %primals_22 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_22]
#   %mm_default_2 : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default_2]
#   %add_8 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=add_8]
#   %getitem_9 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_9]
#   %buf33 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf33]
#   %mul_13 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=mul_13]
#   %primals_23 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_23]
#   %primals_24 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_24]
#   %add_tensor_2 : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_22, %mm_default_2), kwargs = {})
#   %view_16 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor_2, [2, 32, 128]), kwargs = {})
#   %inductor_lookup_seed_default_2 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 2), kwargs = {})
#   %inductor_random_default_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([2, 32, 128], %inductor_lookup_seed_default_2, rand), kwargs = {})
#   %gt_2 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gt.Scalar](args = (%inductor_random_default_2, 0.1), kwargs = {})
#   %mul_11 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%gt_2, %view_16), kwargs = {})
#   %mul_12 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_11, 1.1111111111111112), kwargs = {})
#   %add_10 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_12, %add_8), kwargs = {})
#   %var_mean_2 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_10, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_11 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_8, 1e-12), kwargs = {})
#   %rsqrt_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_11,), kwargs = {})
#   %sub_2 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_10, %getitem_9), kwargs = {})
#   %mul_13 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_2, %rsqrt_2), kwargs = {})
#   %mul_14 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_13, %primals_23), kwargs = {})
#   %add_12 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_14, %primals_24), kwargs = {})
#   %div_2 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_2, 128), kwargs = {})
#   return %inductor_random_default_2,%gt_2,%getitem_9,%buf33,%mul_13,%add_12,%div_2
triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5', '''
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
    triton_meta={'signature': {'in_out_ptr0': '*fp32', 'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'out_ptr1': '*i1', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (10,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5', 'mutated_arg_names': ['in_out_ptr0'], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 214528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5(in_out_ptr0, in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, out_ptr1, out_ptr4, out_ptr5, load_seed_offset, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp6 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_out_ptr0 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp36 = tl.load(in_ptr3 + (r0_1), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = (r0_1 + 128*x0).to(tl.int32)
    tmp2 = tl.rand(tmp0, (tmp1).to(tl.uint32))
    tmp3 = tl.full([1, 1], 0.1, tl.float32)
    tmp4 = tmp2 > tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp22 = (tmp20 / tmp21)
    tmp23 = tmp14 - tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(xmask, tmp25, 0)
    tmp28 = tl.sum(tmp27, 1)[:, None].to(tl.float32)
    tmp29 = tmp13 - tmp22
    tmp30 = tl.full([1, 1], 128.0, tl.float32)
    tmp31 = (tmp28 / tmp30)
    tmp32 = tl.full([1, 1], 1e-12, tl.float32)
    tmp33 = tmp31 + tmp32
    tmp34 = libdevice.rsqrt(tmp33)
    tmp35 = tmp29 * tmp34
    tmp37 = tmp35 * tmp36
    tmp39 = tmp37 + tmp38
    tmp40 = tl.full([1, 1], 0.0078125, tl.float32)
    tmp41 = tmp34 * tmp40
    tl.store(out_ptr1 + (r0_1 + 128*x0), tmp4, xmask)
    tl.store(in_out_ptr0 + (r0_1 + 128*x0), tmp35, xmask)
    tl.store(out_ptr4 + (r0_1 + 128*x0), tmp39, xmask)
    tl.store(out_ptr5 + (x0), tmp41, xmask)
''', device_str='cuda')


# kernel path: /workspace/work/survey/cache/gx/cgxmxfzup32occtjwalz4zhmjcpkhy3uasqxfwj23nw3sht2nbje.py
# Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, add_7, hidden_states_15, sub_5, mul_26, div], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
# Source node to ATen node mapping:
#   add_7 => add_17
#   div => div
#   hidden_states_13 => add_tensor, view_33
#   hidden_states_14 => gt_4, inductor_lookup_seed_default_4, inductor_random_default, mul_22, mul_23
#   hidden_states_15 => add_18, add_19, mul_24, mul_25, rsqrt_4, sub_4, var_mean_4
#   mul_26 => mul_26
#   sub_5 => sub_5
# Graph fragment:
#   %inductor_seeds_default : Tensor "i64[5][1]cuda:0" = PlaceHolder[target=inductor_seeds_default]
#   %inductor_random_default : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=inductor_random_default]
#   %gt_4 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=gt_4]
#   %primals_38 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_38]
#   %mm_default : Tensor "f32[64, 128][128, 1]cuda:0" = PlaceHolder[target=mm_default]
#   %add_15 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0" = PlaceHolder[target=add_15]
#   %getitem_17 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=getitem_17]
#   %buf59 : Tensor "f32[2, 32, 1][32, 1, 64]cuda:0" = PlaceHolder[target=buf59]
#   %primals_39 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_39]
#   %primals_40 : Tensor "f32[128][1]cuda:0" = PlaceHolder[target=primals_40]
#   %add_tensor : Tensor "f32[64, 128][128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%primals_38, %mm_default), kwargs = {})
#   %view_33 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.reshape.default](args = (%add_tensor, [2, 32, 128]), kwargs = {})
#   %inductor_lookup_seed_default_4 : Tensor "i64[][]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_lookup_seed.default](args = (%inductor_seeds_default, 4), kwargs = {})
#   %inductor_random_default : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.prims.inductor_random.default](args = ([2, 32, 128], %inductor_lookup_seed_default_4, rand), kwargs = {})
#   %gt_4 : Tensor "b8[2, 32, 128][4096, 128, 1]cuda:0"[num_users=2] = call_function[target=torch.ops.aten.gt.Scalar](args = (%inductor_random_default, 0.1), kwargs = {})
#   %mul_22 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%gt_4, %view_33), kwargs = {})
#   %mul_23 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_22, 1.1111111111111112), kwargs = {})
#   %add_17 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_23, %add_15), kwargs = {})
#   %var_mean_4 : [num_users=2] = call_function[target=torch.ops.aten.var_mean.correction](args = (%add_17, [2]), kwargs = {correction: 0, keepdim: True})
#   %add_18 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%getitem_16, 1e-12), kwargs = {})
#   %rsqrt_4 : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=3] = call_function[target=torch.ops.aten.rsqrt.default](args = (%add_18,), kwargs = {})
#   %sub_4 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_17, %getitem_17), kwargs = {})
#   %mul_24 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_4, %rsqrt_4), kwargs = {})
#   %mul_25 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%mul_24, %primals_39), kwargs = {})
#   %add_19 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.add.Tensor](args = (%mul_25, %primals_40), kwargs = {})
#   %sub_5 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.sub.Tensor](args = (%add_17, %getitem_17), kwargs = {})
#   %mul_26 : Tensor "f32[2, 32, 128][4096, 128, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.mul.Tensor](args = (%sub_5, %rsqrt_4), kwargs = {})
#   %div : Tensor "f32[2, 32, 1][32, 1, 1]cuda:0"[num_users=1] = call_function[target=torch.ops.aten.div.Tensor](args = (%rsqrt_4, 128), kwargs = {})
#   return %inductor_random_default,%gt_4,%getitem_17,%buf59,%add_19,%mul_26,%div
triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_6 = async_compile.triton('triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_6', '''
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
    triton_meta={'signature': {'in_ptr0': '*i64', 'in_ptr1': '*fp32', 'in_ptr2': '*fp32', 'in_ptr3': '*fp32', 'in_ptr4': '*fp32', 'in_ptr5': '*fp32', 'out_ptr1': '*i1', 'out_ptr4': '*fp32', 'out_ptr5': '*fp32', 'out_ptr6': '*fp32', 'load_seed_offset': 'i32', 'xnumel': 'i32', 'r0_numel': 'i32', 'XBLOCK': 'constexpr'}, 'device': DeviceProperties(type='cuda', index=0, multi_processor_count=82, cc=120, major=12, regs_per_multiprocessor=65536, max_threads_per_multi_processor=1536, max_threads_per_block=1024, warp_size=32), 'constants': {}, 'native_matmul': False, 'enable_fp_fusion': True, 'launch_pdl': False, 'disable_ftz': False, 'configs': [{(0,): [['tt.divisibility', 16]], (1,): [['tt.divisibility', 16]], (2,): [['tt.divisibility', 16]], (3,): [['tt.divisibility', 16]], (4,): [['tt.divisibility', 16]], (5,): [['tt.divisibility', 16]], (6,): [['tt.divisibility', 16]], (7,): [['tt.divisibility', 16]], (8,): [['tt.divisibility', 16]], (9,): [['tt.divisibility', 16]], (11,): [['tt.divisibility', 16]], (12,): [['tt.divisibility', 16]]}]},
    inductor_meta={'grid_type': 'Grid1D', 'kernel_name': 'triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_6', 'mutated_arg_names': [], 'optimize_mem': False, 'no_x_dim': None, 'atomic_add_found': False, 'num_load': 5, 'num_store': 4, 'num_reduction': 4, 'autotune_hints': (), 'tiling_scores': {'x': 512, 'r0_': 214528}, 'backend_hash': '99112F46E34FFE0C7B9EA02CA7CCE3EA132FFF264769496D789923144AFED6EF', 'assert_indirect_indexing': True, 'autotune_local_cache': True, 'autotune_pointwise': True, 'autotune_remote_cache': None, 'force_disable_caches': False, 'dynamic_scale_rblock': True, 'incremental_autotune': False, 'max_autotune': False, 'max_autotune_pointwise': False, 'min_split_scan_rblock': 256, 'spill_threshold': 16, 'store_cubin': False, 'deterministic': False, 'batch_invariant': False, 'force_filter_reduction_configs': False, 'mix_order_reduction_allow_multi_stages': True, 'dynamic_disable_pipelining': True, 'are_deterministic_algorithms_enabled': False}
)
@triton.jit
def triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_6(in_ptr0, in_ptr1, in_ptr2, in_ptr3, in_ptr4, in_ptr5, out_ptr1, out_ptr4, out_ptr5, out_ptr6, load_seed_offset, xnumel, r0_numel, XBLOCK : tl.constexpr):
    xnumel = 64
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
    tmp6 = tl.load(in_ptr1 + (r0_1), None, eviction_policy='evict_last')
    tmp7 = tl.load(in_ptr2 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp12 = tl.load(in_ptr3 + (r0_1 + 128*x0), xmask, eviction_policy='evict_first', other=0.0)
    tmp36 = tl.load(in_ptr4 + (r0_1), None, eviction_policy='evict_last')
    tmp38 = tl.load(in_ptr5 + (r0_1), None, eviction_policy='evict_last')
    tmp0 = tl.load(in_ptr0 + load_seed_offset)
    tmp1 = (r0_1 + 128*x0).to(tl.int32)
    tmp2 = tl.rand(tmp0, (tmp1).to(tl.uint32))
    tmp3 = tl.full([1, 1], 0.1, tl.float32)
    tmp4 = tmp2 > tmp3
    tmp5 = tmp4.to(tl.float32)
    tmp8 = tmp6 + tmp7
    tmp9 = tmp5 * tmp8
    tmp10 = tl.full([1, 1], 1.1111111111111112, tl.float32)
    tmp11 = tmp9 * tmp10
    tmp13 = tmp11 + tmp12
    tmp14 = tl.broadcast_to(tmp13, [XBLOCK, R0_BLOCK])
    tmp16 = tl.where(xmask, tmp14, 0)
    tmp17 = tl.broadcast_to(tmp14, [XBLOCK, R0_BLOCK])
    tmp19 = tl.where(xmask, tmp17, 0)
    tmp20 = tl.sum(tmp19, 1)[:, None].to(tl.float32)
    tmp21 = (tl.full([1, 1], 128, tl.int32)).to(tl.float32)
    tmp22 = (tmp20 / tmp21)
    tmp23 = tmp14 - tmp22
    tmp24 = tmp23 * tmp23
    tmp25 = tl.broadcast_to(tmp24, [XBLOCK, R0_BLOCK])
    tmp27 = tl.where(xmask, tmp25, 0)
    tmp28 = tl.sum(tmp27, 1)[:, None].to(tl.float32)
    tmp29 = tmp13 - tmp22
    tmp30 = tl.full([1, 1], 128.0, tl.float32)
    tmp31 = (tmp28 / tmp30)
    tmp32 = tl.full([1, 1], 1e-12, tl.float32)
    tmp33 = tmp31 + tmp32
    tmp34 = libdevice.rsqrt(tmp33)
    tmp35 = tmp29 * tmp34
    tmp37 = tmp35 * tmp36
    tmp39 = tmp37 + tmp38
    tmp40 = tl.full([1, 1], 0.0078125, tl.float32)
    tmp41 = tmp34 * tmp40
    tl.store(out_ptr1 + (r0_1 + 128*x0), tmp4, xmask)
    tl.store(out_ptr4 + (r0_1 + 128*x0), tmp39, xmask)
    tl.store(out_ptr5 + (r0_1 + 128*x0), tmp35, xmask)
    tl.store(out_ptr6 + (x0), tmp41, xmask)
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
        primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42 = args
        args.clear()
        assert_size_stride_grouped((primals_2, primals_3), ((1, 512), (1, 512)), ((512, 1), (512, 1)), 'input')
        with torch.cuda._DeviceGuard(0):
            torch.cuda.set_device(0)
            buf0 = empty_strided_cuda((1, 32), (32, 1), torch.int64)
            # Topologically Sorted Source Nodes: [position_ids, buffered_token_type_ids, buffered_token_type_ids_1], Original ATen: [aten.slice, aten.expand, aten.gather]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused_expand_gather_slice_0.run(primals_2, primals_3, buf0, 32, stream=raw_stream0)
            del primals_3
            buf6 = empty_strided_cuda((5, ), (1, ), torch.int64)
            # Topologically Sorted Source Nodes: [embeddings_3], Original ATen: [aten.native_dropout]
            aten.randint.low_out(-9223372036854775808, 9223372036854775807, [5], out=buf6)
            assert_size_stride_grouped((primals_1, primals_4, primals_5, primals_6, primals_7, primals_8), ((2, 32), (30522, 128), (2, 128), (512, 128), (128, ), (128, )), ((32, 1), (128, 1), (128, 1), (128, 1), (1, ), (1, )), 'input')
            primals_1 = copy_if_misaligned(primals_1)
            buf1 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf8 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.bool)
            buf5 = buf1; del buf1  # reuse
            buf9 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf67 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [position_ids, buffered_token_type_ids, buffered_token_type_ids_1, token_type_ids, inputs_embeds, token_type_embeddings, embeddings, position_embeddings, embeddings_1, embeddings_2, embeddings_3, div_4], Original ATen: [aten.slice, aten.expand, aten.gather, aten.embedding, aten.add, aten.native_layer_norm, aten.native_dropout, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused_add_embedding_expand_gather_native_dropout_native_layer_norm_native_layer_norm_backward_slice_1.run(buf5, primals_1, primals_4, buf0, primals_5, primals_2, primals_6, buf6, primals_7, primals_8, buf8, buf9, buf67, 0, 64, 128, stream=raw_stream0)
            del primals_4
            del primals_5
            del primals_6
            del primals_8
            assert_size_stride_grouped((primals_10, primals_9), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf10 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embeddings_2, embeddings_3, linear], Original ATen: [aten.native_layer_norm, aten.native_dropout, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_10, reinterpret_tensor(buf9, (64, 128), (128, 1), 0), reinterpret_tensor(primals_9, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf10)
            del primals_10
            assert_size_stride_grouped((primals_12, primals_11), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf11 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embeddings_2, embeddings_3, linear, linear_1], Original ATen: [aten.native_layer_norm, aten.native_dropout, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_12, reinterpret_tensor(buf9, (64, 128), (128, 1), 0), reinterpret_tensor(primals_11, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf11)
            del primals_12
            assert_size_stride_grouped((primals_14, primals_13), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf12 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [embeddings_2, embeddings_3, linear, linear_2], Original ATen: [aten.native_layer_norm, aten.native_dropout, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_14, reinterpret_tensor(buf9, (64, 128), (128, 1), 0), reinterpret_tensor(primals_13, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf12)
            del primals_14
            buf13 = empty_strided_cuda((2, 1, 32, 32), (1024, 1, 32, 1), torch.float32)
            # Topologically Sorted Source Nodes: [attention_mask, batch_arange, q_arange, batch_indices, q_indices, kv_indices, result, ge, result_1, getitem_5, result_2, attention_mask_1, attn_output], Original ATen: [aten._to_copy, aten.arange, aten.add, aten.unsqueeze, aten.new_ones, aten.ge, aten.bitwise_and, aten.index, aten.expand, aten.scalar_tensor, aten.where]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__to_copy_add_arange_bitwise_and_expand_ge_index_new_ones_scalar_tensor_unsqueeze_where_2.run(buf13, 2048, stream=raw_stream0)
            # Topologically Sorted Source Nodes: [attention_mask, batch_arange, q_arange, batch_indices, q_indices, kv_indices, result, ge, result_1, getitem_5, result_2, attention_mask_1, linear, view, query_layer, linear_1, view_1, key_layer, linear_2, view_2, value_layer, attn_output], Original ATen: [aten._to_copy, aten.arange, aten.add, aten.unsqueeze, aten.new_ones, aten.ge, aten.bitwise_and, aten.index, aten.expand, aten._unsafe_view, aten.view, aten.transpose, aten.scalar_tensor, aten.where, aten._scaled_dot_product_efficient_attention]
            buf14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf10, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf11, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf12, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf13, (2, 2, 32, 32), (1024, 0, 32, 1), 0), True, 0.1, scale=0.125)
            buf15 = buf14[0]
            assert_tensor_metadata(buf15, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf15, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf16 = buf14[1]
            assert_tensor_metadata(buf16, (2, 2, 32), (64, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf16, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf17 = buf14[2]
            assert_tensor_metadata(buf17, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf17, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf18 = buf14[3]
            assert_tensor_metadata(buf18, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf18, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf14
            assert_size_stride(primals_15, (128, 128), (1, 128), 'input')
            buf19 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_3, reshape_1, hidden_states], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf15, (64, 128), (128, 1), 0), reinterpret_tensor(primals_15, (128, 128), (128, 1), 0), out=buf19)
            assert_size_stride_grouped((primals_16, primals_17, primals_18), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf21 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.bool)
            buf25 = reinterpret_tensor(buf19, (2, 32, 128), (4096, 128, 1), 0); del buf19  # reuse
            buf26 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf66 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states, hidden_states_1, add_4, hidden_states_2, div_3], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_3.run(buf25, buf6, primals_16, buf9, primals_17, primals_18, buf21, buf26, buf66, 1, 64, 128, stream=raw_stream0)
            del primals_16
            del primals_18
            assert_size_stride_grouped((primals_20, primals_19), ((512, ), (512, 128)), ((1, ), (1, 512)), 'input')
            buf27 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_2, hidden_states_3], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_20, reinterpret_tensor(buf26, (64, 128), (128, 1), 0), reinterpret_tensor(primals_19, (128, 512), (512, 1), 0), alpha=1, beta=1, out=buf27)
            del primals_20
            buf28 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_3, hidden_states_4, hidden_states_5], Original ATen: [aten._unsafe_view, aten.gelu, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_view_4.run(buf27, buf28, 32768, stream=raw_stream0)
            assert_size_stride(primals_21, (128, 512), (1, 128), 'input')
            buf29 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_5], Original ATen: [aten.t, aten.addmm]
            extern_kernels.mm(buf28, reinterpret_tensor(primals_21, (512, 128), (128, 1), 0), out=buf29)
            assert_size_stride_grouped((primals_22, primals_23, primals_24), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf31 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.bool)
            buf35 = reinterpret_tensor(buf29, (2, 32, 128), (4096, 128, 1), 0); del buf29  # reuse
            buf36 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf65 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_5, hidden_states_6, add_5, hidden_states_7, div_2], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5.run(buf35, buf6, primals_22, buf26, primals_23, primals_24, buf31, buf36, buf65, 2, 64, 128, stream=raw_stream0)
            del primals_22
            del primals_24
            assert_size_stride_grouped((primals_26, primals_25), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf37 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_7, linear_6], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_26, reinterpret_tensor(buf36, (64, 128), (128, 1), 0), reinterpret_tensor(primals_25, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf37)
            del primals_26
            assert_size_stride_grouped((primals_28, primals_27), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf38 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_7, linear_6, linear_7], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_28, reinterpret_tensor(buf36, (64, 128), (128, 1), 0), reinterpret_tensor(primals_27, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf38)
            del primals_28
            assert_size_stride_grouped((primals_30, primals_29), ((128, ), (128, 128)), ((1, ), (1, 128)), 'input')
            buf39 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_7, linear_6, linear_8], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_30, reinterpret_tensor(buf36, (64, 128), (128, 1), 0), reinterpret_tensor(primals_29, (128, 128), (128, 1), 0), alpha=1, beta=1, out=buf39)
            del primals_30
            # Topologically Sorted Source Nodes: [attention_mask, batch_arange, q_arange, batch_indices, q_indices, kv_indices, result, ge, result_1, getitem_5, result_2, attention_mask_1, attn_output, linear_6, view_3, query_layer_1, linear_7, view_4, key_layer_1, linear_8, view_5, value_layer_1, attn_output_4], Original ATen: [aten._to_copy, aten.arange, aten.add, aten.unsqueeze, aten.new_ones, aten.ge, aten.bitwise_and, aten.index, aten.expand, aten.scalar_tensor, aten.where, aten._unsafe_view, aten.view, aten.transpose, aten._scaled_dot_product_efficient_attention]
            buf40 = torch.ops.aten._scaled_dot_product_efficient_attention.default(reinterpret_tensor(buf37, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf38, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf39, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf13, (2, 2, 32, 32), (1024, 0, 32, 1), 0), True, 0.1, scale=0.125)
            buf41 = buf40[0]
            assert_tensor_metadata(buf41, (2, 2, 32, 64), (4096, 64, 128, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf41, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf42 = buf40[1]
            assert_tensor_metadata(buf42, (2, 2, 32), (64, 32, 1), torch.float32, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf42, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf43 = buf40[2]
            assert_tensor_metadata(buf43, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf43, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            buf44 = buf40[3]
            assert_tensor_metadata(buf44, (), (), torch.int64, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            assert_alignment(buf44, 16, 'torch.ops.aten._scaled_dot_product_efficient_attention.default')
            del buf40
            assert_size_stride(primals_31, (128, 128), (1, 128), 'input')
            buf45 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [transpose_7, reshape_3, hidden_states_8], Original ATen: [aten.transpose, aten.view, aten.t, aten.addmm]
            extern_kernels.mm(reinterpret_tensor(buf41, (64, 128), (128, 1), 0), reinterpret_tensor(primals_31, (128, 128), (128, 1), 0), out=buf45)
            assert_size_stride_grouped((primals_32, primals_33, primals_34), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf47 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.bool)
            buf51 = reinterpret_tensor(buf45, (2, 32, 128), (4096, 128, 1), 0); del buf45  # reuse
            buf52 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf64 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_8, hidden_states_9, add_6, hidden_states_10, div_1], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_5.run(buf51, buf6, primals_32, buf36, primals_33, primals_34, buf47, buf52, buf64, 3, 64, 128, stream=raw_stream0)
            del primals_32
            del primals_34
            assert_size_stride_grouped((primals_36, primals_35), ((512, ), (512, 128)), ((1, ), (1, 512)), 'input')
            buf53 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_10, hidden_states_11], Original ATen: [aten.native_layer_norm, aten.view, aten.t, aten.addmm]
            extern_kernels.addmm(primals_36, reinterpret_tensor(buf52, (64, 128), (128, 1), 0), reinterpret_tensor(primals_35, (128, 512), (512, 1), 0), alpha=1, beta=1, out=buf53)
            del primals_36
            buf54 = empty_strided_cuda((64, 512), (512, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_11, hidden_states_12, hidden_states_13], Original ATen: [aten._unsafe_view, aten.gelu, aten.view]
            raw_stream0 = get_raw_stream(0)
            triton_poi_fused__unsafe_view_gelu_view_4.run(buf53, buf54, 32768, stream=raw_stream0)
            assert_size_stride(primals_37, (128, 512), (1, 128), 'input')
            buf55 = empty_strided_cuda((64, 128), (128, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_13], Original ATen: [aten.t, aten.addmm]
            extern_kernels.mm(buf54, reinterpret_tensor(primals_37, (512, 128), (128, 1), 0), out=buf55)
            assert_size_stride_grouped((primals_38, primals_39, primals_40), ((128, ), (128, ), (128, )), ((1, ), (1, ), (1, )), 'input')
            buf57 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.bool)
            buf61 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf62 = empty_strided_cuda((2, 32, 128), (4096, 128, 1), torch.float32)
            buf63 = empty_strided_cuda((2, 32, 1), (32, 1, 1), torch.float32)
            # Topologically Sorted Source Nodes: [hidden_states_13, hidden_states_14, add_7, hidden_states_15, sub_5, mul_26, div], Original ATen: [aten.addmm, aten._unsafe_view, aten.native_dropout, aten.add, aten.native_layer_norm, aten.native_layer_norm_backward]
            raw_stream0 = get_raw_stream(0)
            triton_per_fused__unsafe_view_add_addmm_native_dropout_native_layer_norm_native_layer_norm_backward_6.run(buf6, primals_38, buf55, buf52, primals_39, primals_40, buf57, buf61, buf62, buf63, 4, 64, 128, stream=raw_stream0)
            del buf55
            del buf6
            del primals_38
            del primals_40
        return (buf61, primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, reinterpret_tensor(buf0, (2, 32), (0, 1), 0), buf5, buf8, reinterpret_tensor(buf10, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf11, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf12, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf13, (2, 2, 32, 32), (1024, 0, 32, 1), 0), buf15, buf16, buf17, buf18, buf21, buf25, buf27, buf31, buf35, reinterpret_tensor(buf37, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf38, (2, 2, 32, 64), (4096, 64, 128, 1), 0), reinterpret_tensor(buf39, (2, 2, 32, 64), (4096, 64, 128, 1), 0), buf41, buf42, buf43, buf44, buf47, buf51, buf53, buf57, buf62, buf63, reinterpret_tensor(buf54, (512, 64), (1, 512), 0), reinterpret_tensor(buf52, (128, 64), (1, 128), 0), buf64, reinterpret_tensor(buf36, (128, 64), (1, 128), 0), buf65, reinterpret_tensor(buf28, (512, 64), (1, 512), 0), reinterpret_tensor(buf26, (128, 64), (1, 128), 0), buf66, reinterpret_tensor(buf9, (128, 64), (1, 128), 0), buf67, )

runner = Runner(partitions=[])
call = runner.call
recursively_apply_fns = runner.recursively_apply_fns


def get_args():
    from torch._dynamo.testing import rand_strided
    primals_1 = rand_strided((2, 32), (32, 1), device='cuda:0', dtype=torch.int64)
    primals_2 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    primals_3 = rand_strided((1, 512), (512, 1), device='cuda:0', dtype=torch.int64)
    primals_4 = rand_strided((30522, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_5 = rand_strided((2, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_6 = rand_strided((512, 128), (128, 1), device='cuda:0', dtype=torch.float32)
    primals_7 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_8 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_9 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_10 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_11 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_12 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_13 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_14 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_15 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_16 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_17 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_18 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_19 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    primals_20 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_21 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_22 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_23 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_24 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_25 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_26 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_27 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_28 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_29 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_30 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_31 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_32 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_33 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_34 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_35 = rand_strided((512, 128), (1, 512), device='cuda:0', dtype=torch.float32)
    primals_36 = rand_strided((512, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_37 = rand_strided((128, 512), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_38 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_39 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_40 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    primals_41 = rand_strided((128, 128), (1, 128), device='cuda:0', dtype=torch.float32)
    primals_42 = rand_strided((128, ), (1, ), device='cuda:0', dtype=torch.float32)
    return [primals_1, primals_2, primals_3, primals_4, primals_5, primals_6, primals_7, primals_8, primals_9, primals_10, primals_11, primals_12, primals_13, primals_14, primals_15, primals_16, primals_17, primals_18, primals_19, primals_20, primals_21, primals_22, primals_23, primals_24, primals_25, primals_26, primals_27, primals_28, primals_29, primals_30, primals_31, primals_32, primals_33, primals_34, primals_35, primals_36, primals_37, primals_38, primals_39, primals_40, primals_41, primals_42]


def benchmark_compiled_module(args, times=10, repeat=10):
    from torch._inductor.utils import print_performance
    fn = lambda: call(list(args))
    return print_performance(fn, times=times, repeat=repeat, device='cuda')


if __name__ == "__main__":
    from torch._inductor.wrapper_benchmark import compiled_module_main
    args = get_args()
    compiled_module_main('None', lambda times, repeat: benchmark_compiled_module(args, times=times, repeat=repeat))
